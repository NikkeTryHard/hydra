#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"

namespace hydra3::v72::gh200 {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;

}  // namespace hydra3::v72::gh200

namespace hydra3::v72::gh200::heads_edit_detail {

namespace ptx = hydra3::v72::gh200::detail;

__device__ __forceinline__ float2 u32_to_f2(U32 u) noexcept {
    __nv_bfloat162 b;
    *reinterpret_cast<U32*>(&b) = u;
    return __bfloat1622float2(b);
}

__device__ __forceinline__ U32 f2_to_u32(float a, float b) noexcept {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const U32*>(&h);
}

// 3. Vectorized 128-bit float4 / 64-bit bf16x4 EditScorer Backward (GH200)
//    Replaces scalar 1-BF16/1-F32 transactions with 4x wider coalesced vector ops
//    and scales grid across all 132 Hopper SMs + red.global.v4.f32 epilogue!
struct DecodedDescGh200 {
    int kind;
    int src;
    int pri;
    int chi_geom;
    bool src_ok;
    bool pri_ok;
    U32 scal_mask;
    int uniq_cnt;
    U32 uniq_face_pack;
    U32 uniq_n_pack;
    U32 uniq_red_mask;
};

__device__ __forceinline__ int unpack_s8_u32(U32 word, unsigned int byte_idx) noexcept {
    return static_cast<int>(
        static_cast<std::int8_t>(static_cast<std::uint8_t>((word >> (byte_idx * 8U)) & 0xFFU))
    );
}

__device__ __forceinline__ uint4 load_desc16_gh200(const std::int8_t* row) noexcept {
    if ((reinterpret_cast<std::uintptr_t>(row) & 15U) == 0U) {
        return __ldg(reinterpret_cast<const uint4*>(row));
    }
    auto pack4 = [](const std::int8_t* p) -> U32 {
        return static_cast<U32>(static_cast<std::uint8_t>(p[0])) |
            (static_cast<U32>(static_cast<std::uint8_t>(p[1])) << 8U) |
            (static_cast<U32>(static_cast<std::uint8_t>(p[2])) << 16U) |
            (static_cast<U32>(static_cast<std::uint8_t>(p[3])) << 24U);
    };
    return make_uint4(pack4(row), pack4(row + 4), pack4(row + 8), pack4(row + 12));
}

__device__ __forceinline__ DecodedDescGh200 decode_desc_gh200(const std::int8_t* row) noexcept {
    const uint4 q = load_desc16_gh200(row);
    DecodedDescGh200 d{};
    const int kr = unpack_s8_u32(q.x, 1U);
    d.kind = (kr < 0) ? 0 : ((kr >= kV72ActionKindCount) ? (kV72ActionKindCount - 1) : kr);
    d.src = unpack_s8_u32(q.x, 2U);
    d.src_ok = (d.src >= 0 && d.src < kV72SeatTokens);
    d.pri = unpack_s8_u32(q.x, 3U);
    d.pri_ok = (d.pri >= 0 && d.pri < kV72TileFaces);

    const int rf_arr0 = unpack_s8_u32(q.y, 3U);
    const int rf_arr1 = unpack_s8_u32(q.z, 0U);
    const int rf_arr2 = unpack_s8_u32(q.z, 1U);
    const int rf_arr3 = unpack_s8_u32(q.z, 2U);
    const int rr_arr0 = unpack_s8_u32(q.z, 3U);
    const int rr_arr1 = unpack_s8_u32(q.w, 0U);
    const int rr_arr2 = unpack_s8_u32(q.w, 1U);
    const int rr_arr3 = unpack_s8_u32(q.w, 2U);

    d.chi_geom = -1;
    if (d.kind == 4 && d.pri_ok) {
        if (rf_arr0 >= 0 && rf_arr0 < kV72TileFaces && rf_arr1 >= 0 && rf_arr1 < kV72TileFaces) {
            const int lo_r = (rf_arr0 < rf_arr1) ? rf_arr0 : rf_arr1;
            const int hi_r = (rf_arr0 > rf_arr1) ? rf_arr0 : rf_arr1;
            if (lo_r == d.pri + 1 && hi_r == d.pri + 2) {
                d.chi_geom = 0;
            } else if (lo_r == d.pri - 1 && hi_r == d.pri + 1) {
                d.chi_geom = 1;
            } else if (lo_r == d.pri - 2 && hi_r == d.pri - 1) {
                d.chi_geom = 2;
            }
        }
    }

    U32 sm = ((d.pri_ok && unpack_s8_u32(q.y, 0U) > 0) ? 1U : 0U) |
        ((unpack_s8_u32(q.y, 1U) > 0) ? 2U : 0U) | ((unpack_s8_u32(q.y, 2U) > 0) ? 4U : 0U) |
        ((unpack_s8_u32(q.w, 3U) > 0) ? 8U : 0U) | (d.src_ok ? 16U : 0U) | (d.pri_ok ? 32U : 0U);

    U32 rem_pack = 0xFFFFFFFFU;
    U32 rred_mask = 0U;
    auto push_rem = [&](unsigned int ju, int rf, int rr) {
        if (rf >= 0 && rf < kV72TileFaces) {
            rem_pack &= ~(0xFFU << (ju * 8U));
            rem_pack |= (static_cast<U32>(rf) << (ju * 8U));
            sm |= (1U << (6U + ju));
            if (rr > 0) {
                rred_mask |= (1U << ju);
                sm |= (1U << (10U + ju));
            }
        }
    };
    push_rem(0U, rf_arr0, rr_arr0);
    push_rem(1U, rf_arr1, rr_arr1);
    push_rem(2U, rf_arr2, rr_arr2);
    push_rem(3U, rf_arr3, rr_arr3);
    d.scal_mask = sm;

    int uc = 0;
    U32 uf_pack = 0U;
    U32 un_pack = 0U;
    U32 ur_mask = 0U;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const U32 f = (rem_pack >> (static_cast<unsigned int>(i) * 8U)) & 0xFFU;
        if (f == 0xFFU) {
            continue;
        }
        bool seen = false;
#pragma unroll
        for (int j = 0; j < i; ++j) {
            if (((rem_pack >> (static_cast<unsigned int>(j) * 8U)) & 0xFFU) == f) {
                seen = true;
            }
        }
        if (seen) {
            continue;
        }
        U32 cnt = 0U;
        U32 has_r = 0U;
#pragma unroll
        for (int j = i; j < 4; ++j) {
            if (((rem_pack >> (static_cast<unsigned int>(j) * 8U)) & 0xFFU) == f) {
                ++cnt;
                has_r |= ((rred_mask >> static_cast<unsigned int>(j)) & 1U);
            }
        }
        const unsigned int ucu = static_cast<unsigned int>(uc);
        uf_pack |= (f << (ucu * 8U));
        un_pack |= (((cnt > 4U ? 4U : cnt) - 1U) << (ucu * 2U));
        ur_mask |= (has_r << ucu);
        ++uc;
    }
    d.uniq_cnt = uc;
    d.uniq_face_pack = uf_pack;
    d.uniq_n_pack = un_pack;
    d.uniq_red_mask = ur_mask;
    return d;
}

__device__ __forceinline__ float siluf_fast_gh200(float x) noexcept {
    return x * __frcp_rn(1.0F + __expf(-x));
}

__device__ __forceinline__ float dsilu_fast(float x) noexcept {
    const float s = __frcp_rn(1.0F + __expf(-x));
    return s * fmaf(x, 1.0F - s, 1.0F);
}

__device__ __forceinline__ void add_vec12_bf16(
    float acc[12],
    const Bf16* base_ptr,
    int col_u4,
    int col_u2
) noexcept {
    const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(base_ptr + col_u4));
    const uint2 u2 = __ldg(reinterpret_cast<const uint2*>(base_ptr + col_u2));
    const float2 f0 = u32_to_f2(u4.x);
    const float2 f1 = u32_to_f2(u4.y);
    const float2 f2 = u32_to_f2(u4.z);
    const float2 f3 = u32_to_f2(u4.w);
    const float2 f4 = u32_to_f2(u2.x);
    const float2 f5 = u32_to_f2(u2.y);
    acc[0] += f0.x;
    acc[1] += f0.y;
    acc[2] += f1.x;
    acc[3] += f1.y;
    acc[4] += f2.x;
    acc[5] += f2.y;
    acc[6] += f3.x;
    acc[7] += f3.y;
    acc[8] += f4.x;
    acc[9] += f4.y;
    acc[10] += f5.x;
    acc[11] += f5.y;
}

__device__ __forceinline__ void add_vec8_bf16(
    float acc[8],
    const Bf16* base_ptr,
    int col_u4
) noexcept {
    const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(base_ptr + col_u4));
    const float2 f0 = u32_to_f2(u4.x);
    const float2 f1 = u32_to_f2(u4.y);
    const float2 f2 = u32_to_f2(u4.z);
    const float2 f3 = u32_to_f2(u4.w);
    acc[0] += f0.x;
    acc[1] += f0.y;
    acc[2] += f1.x;
    acc[3] += f1.y;
    acc[4] += f2.x;
    acc[5] += f2.y;
    acc[6] += f3.x;
    acc[7] += f3.y;
}

__device__ __forceinline__ float dot_cf16_bf16(uint4 cf0, uint4 cf1, const Bf16* w_row) noexcept {
    const auto* wp = reinterpret_cast<const uint4*>(w_row);
    const uint4 w0 = __ldg(wp);
    const uint4 w1 = __ldg(wp + 1);
    auto d4 = [](uint4 a, uint4 b) -> float {
        const float2 a0 = u32_to_f2(a.x);
        const float2 a1 = u32_to_f2(a.y);
        const float2 a2 = u32_to_f2(a.z);
        const float2 a3 = u32_to_f2(a.w);
        const float2 b0 = u32_to_f2(b.x);
        const float2 b1 = u32_to_f2(b.y);
        const float2 b2 = u32_to_f2(b.z);
        const float2 b3 = u32_to_f2(b.w);
        return fmaf(
            a0.x,
            b0.x,
            fmaf(
                a0.y,
                b0.y,
                fmaf(
                    a1.x,
                    b1.x,
                    fmaf(
                        a1.y,
                        b1.y,
                        fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, fmaf(a3.x, b3.x, a3.y * b3.y)))
                    )
                )
            )
        );
    };
    return d4(cf0, w0) + d4(cf1, w1);
}

__device__ __forceinline__ void f4_accum(float* dst, float4 add) noexcept {
    const float4 cur = *reinterpret_cast<const float4*>(dst);
    *reinterpret_cast<float4*>(dst) =
        make_float4(cur.x + add.x, cur.y + add.y, cur.z + add.z, cur.w + add.w);
}

__device__ __forceinline__ uint4 silu_bwd_u4_accum(uint4 pre_u, uint4 da_u, float db[8]) noexcept {
    auto pair = [](U32 pu, U32 du, float& b0, float& b1) -> U32 {
        const float2 pf = u32_to_f2(pu);
        const float2 df = u32_to_f2(du);
        const float o0 = df.x * dsilu_fast(pf.x);
        const float o1 = df.y * dsilu_fast(pf.y);
        b0 += o0;
        b1 += o1;
        return f2_to_u32(o0, o1);
    };
    return make_uint4(
        pair(pre_u.x, da_u.x, db[0], db[1]),
        pair(pre_u.y, da_u.y, db[2], db[3]),
        pair(pre_u.z, da_u.z, db[4], db[5]),
        pair(pre_u.w, da_u.w, db[6], db[7])
    );
}

}  // namespace hydra3::v72::gh200::heads_edit_detail

namespace hydra3::v72::gh200 {
using namespace heads_edit_detail;
}  // namespace hydra3::v72::gh200
