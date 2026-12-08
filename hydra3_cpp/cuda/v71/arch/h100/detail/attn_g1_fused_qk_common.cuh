#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "v71/arch/h100/detail/attn_g1_tc_common.cuh"
#include "v71/arch/h100/detail/h100_ptx.cuh"
#include "v71/arch/h100/detail/h100_vec_helpers.cuh"

namespace hydra3::v71::kernels::h100_fused_qk {

using namespace h100_attn_tc;
using detail::dot4_f32;
using detail::f4_scale;
using detail::f4_zero;
using h100_vec::f4_mul;
using h100_vec::shfl_sum;
using h100_vec::u2f2;

inline constexpr int kRingSlots = 5;
inline constexpr float kInvD = 1.0F / static_cast<float>(kD);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
inline constexpr int kFwdMinBlocks = 9;
inline constexpr int kBwdMinBlocks = 6;
#else
inline constexpr int kFwdMinBlocks = 6;
inline constexpr int kBwdMinBlocks = 4;
#endif

struct BatchLayout {
    Sz w, qs, bt, no, qo, go, ko, vo, lo;
};

struct RstdOut {
    float* s_rs;
    float* g_rs;
    Sz bt;
    int h, heads;
};

[[nodiscard]] inline bool al16(const void* p) noexcept {
    return (p == nullptr) || ((reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U);
}

__device__ __forceinline__ BatchLayout make_layout(int b, int h, int heads) {
    const Sz w = sz(heads) * sz(kD), qs = 4U * w, ho = sz(h) * sz(kD), bt = sz(b) * sz(kS);
    const Sz qb = bt * qs + ho;
    return {w, qs, bt, bt * w + ho, qb, qb + w, qb + 2U * w, qb + 3U * w, sz(b * heads + h) * kS};
}

__device__ __forceinline__ void unpack_u4(uint4 u, float4& lo, float4& hi) {
    const float2 a = u2f2(u.x), b = u2f2(u.y), c = u2f2(u.z), d = u2f2(u.w);
    lo = make_float4(a.x, a.y, b.x, b.y);
    hi = make_float4(c.x, c.y, d.x, d.y);
}

__device__ __forceinline__ uint4 pack_u4(float4 lo, float4 hi) {
    const U32 x = pack_bf16x2(lo.x, lo.y), y = pack_bf16x2(lo.z, lo.w);
    return make_uint4(x, y, pack_bf16x2(hi.x, hi.y), pack_bf16x2(hi.z, hi.w));
}

__device__ __forceinline__ float bf8_sq(uint4 u) {
    float4 a, b;
    unpack_u4(u, a, b);
    return dot4_f32(a, a) + dot4_f32(b, b);
}

__device__ __forceinline__ uint4 scale_bf8(uint4 u, float rs, float4 g0, float4 g1) {
    float4 a, b;
    unpack_u4(u, a, b);
    return pack_u4(f4_mul(f4_scale(a, rs), g0), f4_mul(f4_scale(b, rs), g1));
}

__device__ __forceinline__ void load_gamma_smem(
    float* s_qg,
    float* s_kg,
    const float* qg,
    const float* kg,
    Sz ho
) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < kD / 4) {
        const float4 one = make_float4(1.0F, 1.0F, 1.0F, 1.0F);
        reinterpret_cast<float4*>(s_qg)[tid] =
            (qg != nullptr) ? reinterpret_cast<const float4*>(qg + ho)[tid] : one;
        reinterpret_cast<float4*>(s_kg)[tid] =
            (kg != nullptr) ? reinterpret_cast<const float4*>(kg + ho)[tid] : one;
    }
}

__device__ __forceinline__ void load_mat_async(Bf16* dst, const Bf16* src, Sz base, Sz st) {
    auto* dv = reinterpret_cast<uint4*>(dst);
#pragma unroll 1
    for (int i = static_cast<int>(threadIdx.x); i < kSmemRows * kOTiles; i += kThreads) {
        const int r = i >> 3, c = i & 7;
        const bool ok = (r < kS);
        const Sz off = ok ? (base + sz(r) * st + sz(c * 8)) : base;
        h100_ptx::cp_async_cg_16_l2_256b<false>(dv + r * kOTiles + swiz_d(r, c), src + off, ok);
    }
}

// 0-reg L1 sector prefetch: 4 lanes (gc = 0..3) at +gc*16 BF16 (= +gc*32 B) cover all 4x 32B
// sectors of a 128B row in 2 insns/warp (r0 and r1).
__device__ __forceinline__ void prefetch_row_l1(
    const Bf16* base,
    Sz off,
    Sz st,
    int r0,
    int r1,
    int gc
) {
    const U32 st32 = static_cast<U32>(st), col32 = static_cast<U32>(gc * 16);
    const Bf16* p = base + off;
    if (r0 < kS) {
        h100_ptx::prefetch_global_l1(p + static_cast<U32>(r0) * st32 + col32);
    }
    if (r1 < kS) {
        h100_ptx::prefetch_global_l1(p + static_cast<U32>(r1) * st32 + col32);
    }
}

__device__ __forceinline__ void quad_to_frag_a(FragA& a, int k0, int gc, uint4 q0, uint4 q1) {
    transpose_4x4_u32_quad(gc, q0.x, q0.y, q0.z, q0.w);
    transpose_4x4_u32_quad(gc, q1.x, q1.y, q1.z, q1.w);
    a[k0] = {q0.x, q1.x, q0.y, q1.y};
    a[k0 + 1] = {q0.z, q1.z, q0.w, q1.w};
}

__device__ __forceinline__ void st_quad(Bf16* dst, Sz o0, Sz o1, int3 rc, U32 a[4], U32 b[4]) {
    transpose_4x4_u32_quad(rc.z, a[0], a[1], a[2], a[3]);
    transpose_4x4_u32_quad(rc.z, b[0], b[1], b[2], b[3]);
    if (rc.x < kS) {
        h100_ptx::st_global_v4_u32(dst + o0, uint4{a[0], a[1], a[2], a[3]});
    }
    if (rc.y < kS) {
        h100_ptx::st_global_v4_u32(dst + o1, uint4{b[0], b[1], b[2], b[3]});
    }
}

template <bool kWriteDst, bool kZeroPad>
__device__ __forceinline__ void norm_smem(
    const Bf16* src,
    Bf16* dst,
    RstdOut ro,
    const float* s_g,
    bool has_rs,
    float eps
) {
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, ln = tid & 31;
    const int rg = ln >> 3, rc = ln & 7;
    const auto* sv = reinterpret_cast<const uint4*>(src);
    auto* dv = reinterpret_cast<uint4*>(dst);
    const float4 g0 = kWriteDst ? reinterpret_cast<const float4*>(s_g)[rc * 2] : f4_zero();
    const float4 g1 = kWriteDst ? reinterpret_cast<const float4*>(s_g)[rc * 2 + 1] : f4_zero();
    constexpr int kLim = kZeroPad ? kSmemRows : kS;
#pragma unroll 1
    for (int it = 0; it < 4; ++it) {
        if (warp * 16 + it * 4 >= kLim) {
            break;
        }
        const int r = warp * 16 + it * 4 + rg;
        const uint4 raw = (r < kS) ? sv[r * kOTiles + swiz_d(r, rc)] : uint4{};
        float rs = 0.0F;
        if (has_rs) {
            rs = (r < kS) ? ro.s_rs[r] : 0.0F;
        } else {
            const float sq = shfl_sum<4>(bf8_sq(raw));
            if (r < kS) {
                rs = rsqrtf(sq * kInvD + eps);
                if (rc == 0) {
                    st_if(ro.s_rs != nullptr, ro.s_rs, sz(r), rs);
                    st_if(
                        ro.g_rs != nullptr,
                        ro.g_rs,
                        (ro.bt + sz(r)) * sz(ro.heads) + sz(ro.h),
                        rs
                    );
                }
            }
        }
        if constexpr (kWriteDst) {
            if (r < kS) {
                dv[r * kOTiles + swiz_d(r, rc)] = scale_bf8(raw, rs, g0, g1);
            } else if constexpr (kZeroPad) {
                if (r < kSmemRows) {
                    dv[r * kOTiles + swiz_d(r, rc)] = uint4{};
                }
            }
        }
    }
}

[[nodiscard]] inline dim3 make_balanced_persistent_grid(
    int batch,
    int heads,
    int occ,
    int sm_count
) noexcept {
    const int eff_sm = std::max(1, sm_count);
    const int max_bph = std::min(batch, std::max(1, (eff_sm * occ) / heads));
    const int iters = (batch + max_bph - 1) / max_bph;
    const int opt_bph = (batch + iters - 1) / iters;
    return dim3(static_cast<unsigned int>(opt_bph), static_cast<unsigned int>(heads));
}

}  // namespace hydra3::v71::kernels::h100_fused_qk
