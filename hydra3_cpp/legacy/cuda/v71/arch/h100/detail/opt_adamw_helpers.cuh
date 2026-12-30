#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "hydra3/v71/arch/h100_opt.cuh"

namespace hydra3::v71::kernels::h100_opt {

using Sz = std::size_t;

// One 64-bit SplitMix64 hash supplies 4 independent 16-bit uniform random lanes for float4 SR,
// cutting 64-bit emulated integer multiplies by 4x on Hopper vs scalar per-element hashing.
__device__ __forceinline__ std::uint64_t splitmix64_vec4(
    std::uint64_t seed,
    std::uint32_t step,
    Sz idx4
) {
    std::uint64_t z = seed ^ (static_cast<std::uint64_t>(step) * 0x9E3779B97F4A7C15ULL) ^
        (static_cast<std::uint64_t>(idx4) * 0xBF58476D1CE4E5B9ULL);
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

__device__ __forceinline__ __nv_bfloat16 sr_cast_f32_to_bf16(float x, std::uint32_t rand16) {
    const std::uint32_t bits = __float_as_uint(x);
    const std::uint32_t abs_bits = bits & 0x7FFFFFFFU;
    if (abs_bits >= 0x7F800000U) {
        return __float2bfloat16(x);
    }
    if (abs_bits >= 0x7F7F0000U) {
        const std::uint32_t sign_hi = (bits >> 16U) & 0x8000U;
        return __ushort_as_bfloat16(static_cast<unsigned short>(sign_hi | 0x7F7FU));
    }
    const std::uint32_t rounded = bits + (rand16 & 0xFFFFU);
    return __ushort_as_bfloat16(static_cast<unsigned short>(rounded >> 16U));
}

__device__ __forceinline__ float lr_from_grp(const CautiousAdamWConfig& cfg, std::uint8_t grp) {
    return (grp == 0U) ? cfg.lr_enc : ((grp == 1U) ? cfg.lr_scorer : cfg.lr_critic);
}

__device__ __forceinline__ float wd_rate_from_grp(
    const CautiousAdamWConfig& cfg,
    std::uint8_t grp
) {
    return (grp == 2U && cfg.weight_decay_critic >= 0.0F) ? cfg.weight_decay_critic
                                                          : cfg.weight_decay;
}

__device__ __forceinline__ int adamw_find_span(const AdamWMetaSpan* s_spans, int last_sp, Sz elem) {
    int lo = 0;
    int hi = last_sp;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (elem < static_cast<Sz>(s_spans[mid].end_elem)) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo;
}

__device__ __forceinline__ AdamWMetaSpan
adamw_span_at(const AdamWMetaSpan* s_spans, int last_sp, Sz ek, int& lsp) {
    while (lsp < last_sp && ek >= static_cast<Sz>(s_spans[lsp].end_elem)) {
        ++lsp;
    }
    return s_spans[lsp];
}

__device__ __forceinline__ uchar4
adamw_lookup_grp4(const AdamWMetaSpan* s_spans, int last_sp, Sz i4, int& sp) {
    const Sz e0 = i4 << 2U;
    while (sp < last_sp && e0 >= static_cast<Sz>(s_spans[sp].end_elem)) {
        ++sp;
    }
    const AdamWMetaSpan cur = s_spans[sp];
    if (e0 + 3U < static_cast<Sz>(cur.end_elem) || sp == last_sp) {
        return make_uchar4(cur.lr_group, cur.lr_group, cur.lr_group, cur.lr_group);
    }
    int lsp = sp;
    const std::uint8_t g0 = adamw_span_at(s_spans, last_sp, e0 + 0U, lsp).lr_group;
    const std::uint8_t g1 = adamw_span_at(s_spans, last_sp, e0 + 1U, lsp).lr_group;
    const std::uint8_t g2 = adamw_span_at(s_spans, last_sp, e0 + 2U, lsp).lr_group;
    const std::uint8_t g3 = adamw_span_at(s_spans, last_sp, e0 + 3U, lsp).lr_group;
    sp = lsp;
    return make_uchar4(g0, g1, g2, g3);
}

__device__ __forceinline__ void adamw_lookup_meta4(
    const AdamWMetaSpan* s_spans,
    int last_sp,
    Sz i4,
    int& sp,
    uchar4& gp,
    uchar4& wd
) {
    const Sz e0 = i4 << 2U;
    while (sp < last_sp && e0 >= static_cast<Sz>(s_spans[sp].end_elem)) {
        ++sp;
    }
    const AdamWMetaSpan cur = s_spans[sp];
    if (e0 + 3U < static_cast<Sz>(cur.end_elem) || sp == last_sp) {
        gp = make_uchar4(cur.lr_group, cur.lr_group, cur.lr_group, cur.lr_group);
        wd = make_uchar4(cur.wd_mode, cur.wd_mode, cur.wd_mode, cur.wd_mode);
        return;
    }
    int lsp = sp;
    const AdamWMetaSpan s0 = adamw_span_at(s_spans, last_sp, e0 + 0U, lsp);
    const AdamWMetaSpan s1 = adamw_span_at(s_spans, last_sp, e0 + 1U, lsp);
    const AdamWMetaSpan s2 = adamw_span_at(s_spans, last_sp, e0 + 2U, lsp);
    const AdamWMetaSpan s3 = adamw_span_at(s_spans, last_sp, e0 + 3U, lsp);
    sp = lsp;
    gp = make_uchar4(s0.lr_group, s1.lr_group, s2.lr_group, s3.lr_group);
    wd = make_uchar4(s0.wd_mode, s1.wd_mode, s2.wd_mode, s3.wd_mode);
}

}  // namespace hydra3::v71::kernels::h100_opt
