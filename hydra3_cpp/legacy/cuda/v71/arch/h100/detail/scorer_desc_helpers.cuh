#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v71/config.hpp"

namespace hydra3::v71::kernels::h100_scorer {

using Sz = std::size_t;

inline constexpr int kScalarFlagCount = 14;
inline constexpr float kMaxOwnCountF = 4.0F;
inline constexpr float kInvMaxOwnCount = 0.25F;

static_assert(kActionWidth == 16, "h100 scorer assumes 16-byte action descriptors");

__device__ __forceinline__ int i8_lane(unsigned int word, unsigned int shift) {
    return static_cast<int>(static_cast<std::int8_t>(static_cast<std::uint8_t>(word >> shift)));
}

__device__ __forceinline__ void f2_add_ip(float2& dst, float2 v) {
    dst.x += v.x;
    dst.y += v.y;
}

struct DecodedDescH100 {
    int kind, src_raw, pri_raw;
    bool src_ok, pri_ok;
    std::uint32_t scal_mask, rem_pack, red_mask;
};

struct EditFaceH100 {
    int face, cnt;
    float bc, br, ac, ar;
};

// Bit-exact 128-bit descriptor decode matching v71_scorer_softcap.cu::decode_desc_i8_row.
__device__ __forceinline__ DecodedDescH100 decode_desc_i8_u4(const std::int8_t* row) {
    const uint4 raw = reinterpret_cast<const uint4*>(row)[0];
    DecodedDescH100 d{};
    const int k_raw = i8_lane(raw.x, 8U);
    d.kind = (k_raw < 0) ? 0 : ((k_raw >= kActionKindCount) ? (kActionKindCount - 1) : k_raw);
    d.src_raw = i8_lane(raw.x, 16U);
    d.src_ok = (d.src_raw >= 0 && d.src_raw < kSeatTokens);
    d.pri_raw = i8_lane(raw.x, 24U);
    d.pri_ok = (d.pri_raw >= 0 && d.pri_raw < kTileFaces);
    std::uint32_t sm = ((d.pri_ok && i8_lane(raw.y, 0U) > 0) ? 1U : 0U) |
        ((i8_lane(raw.y, 8U) > 0) ? 2U : 0U) | ((i8_lane(raw.y, 16U) > 0) ? 4U : 0U) |
        ((i8_lane(raw.w, 24U) > 0) ? 8U : 0U) | (d.src_ok ? 16U : 0U) | (d.pri_ok ? 32U : 0U);
    const int rem[4] =
        {i8_lane(raw.y, 24U), i8_lane(raw.z, 0U), i8_lane(raw.z, 8U), i8_lane(raw.z, 16U)};
    const int rred[4] =
        {i8_lane(raw.z, 24U), i8_lane(raw.w, 0U), i8_lane(raw.w, 8U), i8_lane(raw.w, 16U)};
    d.rem_pack = 0U;
    d.red_mask = 0U;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const bool rok = (rem[j] >= 0 && rem[j] < kTileFaces);
        const unsigned int ju = static_cast<unsigned int>(j);
        d.rem_pack |= (rok ? static_cast<std::uint32_t>(rem[j]) : 0xFFU) << (ju * 8U);
        if (rok) {
            sm |= 1U << (6U + ju);
            if (rred[j] > 0) {
                d.red_mask |= (1U << ju);
                sm |= 1U << (10U + ju);
            }
        }
    }
    d.scal_mask = sm;
    return d;
}

__device__ __forceinline__ bool next_unique_edit_face_h100(
    const DecodedDescH100& d,
    int i,
    const float* s_own_cnt,
    const float* s_own_red,
    EditFaceH100& out
) {
    const std::uint32_t f_u = (d.rem_pack >> (static_cast<unsigned int>(i) * 8U)) & 0xFFU;
    if (f_u == 0xFFU) {
        return false;
    }
    bool dup = false;
    int cnt = 0, rsum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (((d.rem_pack >> (static_cast<unsigned int>(j) * 8U)) & 0xFFU) == f_u) {
            if (j < i) {
                dup = true;
            } else {
                ++cnt;
                rsum += static_cast<int>((d.red_mask >> static_cast<unsigned int>(j)) & 1U);
            }
        }
    }
    if (dup) {
        return false;
    }
    out.face = static_cast<int>(f_u);
    out.cnt = cnt;
    out.bc = s_own_cnt[out.face];
    out.br = s_own_red[out.face];
    out.ac = fminf(fmaxf(out.bc - static_cast<float>(cnt), 0.0F), kMaxOwnCountF);
    out.ar = fminf(fmaxf(out.br - static_cast<float>(rsum), 0.0F), 1.0F);
    return true;
}

__device__ __forceinline__ void load_own_tile_stats_h100(
    const float* tokens_f32,
    int b,
    int token_width,
    int tid,
    float* s_own_cnt,
    float* s_own_red
) {
    if (tid >= kTileFaces) {
        return;
    }
    if (tokens_f32 != nullptr) {
        const Sz base = (static_cast<Sz>(b) * static_cast<Sz>(kTokenCount) + static_cast<Sz>(tid)) *
            static_cast<Sz>(token_width);
        s_own_cnt[tid] = fminf(fmaxf(tokens_f32[base + 0U], 0.0F), kMaxOwnCountF);
        s_own_red[tid] = fminf(fmaxf(tokens_f32[base + 1U], 0.0F), 1.0F);
    } else {
        s_own_cnt[tid] = 0.0F;
        s_own_red[tid] = 0.0F;
    }
}

}  // namespace hydra3::v71::kernels::h100_scorer
