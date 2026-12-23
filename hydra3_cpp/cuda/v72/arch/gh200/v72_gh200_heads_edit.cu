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
namespace {

namespace ptx = hydra3::v72::gh200::detail;
using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;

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

// 3A-256. Vectorized 100%-Active-Lane Exact W=256 EditScorer Forward (GH200)
//         4 warps/CTA (1 warp/candidate, 32 lanes x 1 uint4 = 256 exact, 0 uint2 tail!),
//         caches transposed w_cand_feat[16][256] (8 KiB SMEM) once per CTA to eliminate 512
//         uncoalesced L1/TEX cache-line misses per warp per candidate, skips h_pre_out writes
//         during inference when v.h_pre_out == nullptr, and keeps STACK: 0!
template <bool kHasV73>
__global__ void __launch_bounds__(128, kHasV73 ? 4 : 6) v72_edit_scorer_fwd_gh200_w256_kernel(
    EditScorerV72Config cfg,
    EditScorerV72FwdViews v
) {
    alignas(16) __shared__ Bf16 s_wcf_t[kHasV73 ? 16 : 1][kHasV73 ? 256 : 1];

    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const int lc = static_cast<int>(v.legal_count[b]);
    if (lc <= 0) {
        return;
    }
    const Sz off = static_cast<Sz>(v.offsets[b]);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..3
    const int lane = tid & 31;  // 0..31
    const int col = lane * 8;  // 0..248 (covers 0..255 exact)

    const bool use_cf = kHasV73 && (v.w_cand_feat != nullptr && v.cand_feat_bf16 != nullptr);
    if constexpr (kHasV73) {
        if (use_cf) {
            const auto* wcf_u4 = reinterpret_cast<const uint4*>(v.w_cand_feat);
            auto store_pair = [&](int f, int row, U32 u) {
                s_wcf_t[f + 0][row] =
                    __ushort_as_bfloat16(static_cast<unsigned short>(u & 0xFFFFU));
                s_wcf_t[f + 1][row] = __ushort_as_bfloat16(static_cast<unsigned short>(u >> 16U));
            };
            for (int idx = tid; idx < 512; idx += 128) {
                const int row = idx >> 1;
                const int f0 = (idx & 1) << 3;
                const uint4 wv = __ldg(wcf_u4 + idx);
                store_pair(f0 + 0, row, wv.x);
                store_pair(f0 + 2, row, wv.y);
                store_pair(f0 + 4, row, wv.z);
                store_pair(f0 + 6, row, wv.w);
            }
            __syncthreads();
        }
    }

    float base_f[8]{};
    add_vec8_bf16(base_f, v.glob_proj + static_cast<Sz>(b) * 256U, col);
    add_vec8_bf16(base_f, v.b_scorer, col);
    if constexpr (kHasV73) {
        if (v.hero_seat_proj != nullptr) {
            add_vec8_bf16(base_f, v.hero_seat_proj + static_cast<Sz>(b) * 256U, col);
        }
    }

    const Bf16* tp_b = v.tile_prim + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * 256U;
    const Bf16* te_b = v.tile_edit + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * 256U;
    const Bf16* sp_b = v.seat_proj + static_cast<Sz>(b) * static_cast<Sz>(kV72SeatTokens) * 256U;
    const bool want_pre = (v.h_pre_out != nullptr);

    for (int k = warp; k < lc; k += 4) {
        const Sz crow = off + static_cast<Sz>(k);
        const DecodedDescGh200 d = decode_desc_gh200(v.desc_i8 + crow * kV72ActionDescWidth);

        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = base_f[i];
        }

        const Bf16* pri_p = d.pri_ok ? (tp_b + static_cast<Sz>(d.pri) * 256U) : v.null_prim;
        const Bf16* src_p = d.src_ok ? (sp_b + static_cast<Sz>(d.src) * 256U) : v.null_seat;
        add_vec8_bf16(acc, pri_p, col);
        add_vec8_bf16(acc, src_p, col);
        add_vec8_bf16(acc, v.kind_emb + static_cast<Sz>(d.kind) * 256U, col);

        U32 mask = d.scal_mask;
        while (mask != 0U) {
            const int bit = __ffs(static_cast<int>(mask)) - 1;
            mask &= (mask - 1U);
            add_vec8_bf16(acc, v.scal_emb + static_cast<Sz>(bit) * 256U, col);
        }

        for (int u = 0; u < d.uniq_cnt; ++u) {
            const unsigned int uu = static_cast<unsigned int>(u);
            const int f = static_cast<int>((d.uniq_face_pack >> (uu * 8U)) & 0xFFU);
            const int cn = static_cast<int>((d.uniq_n_pack >> (uu * 2U)) & 3U);
            add_vec8_bf16(acc, te_b + static_cast<Sz>(f) * 256U, col);
            add_vec8_bf16(acc, v.edit_cnt_emb + static_cast<Sz>(cn) * 256U, col);
            if (((d.uniq_red_mask >> uu) & 1U) != 0U) {
                add_vec8_bf16(acc, v.edit_red_emb, col);
            }
        }

        if constexpr (kHasV73) {
            if (v.chi_geom_emb != nullptr && d.chi_geom >= 0) {
                add_vec8_bf16(acc, v.chi_geom_emb + static_cast<Sz>(d.chi_geom) * 256U, col);
            }
            if (use_cf) {
                const auto* cfp = reinterpret_cast<const uint4*>(v.cand_feat_bf16 + crow * 16U);
                auto fma_wcf_row = [&](int f_idx, float cf_val) {
                    const uint4 wv = *reinterpret_cast<const uint4*>(&s_wcf_t[f_idx][col]);
                    const float2 w0 = u32_to_f2(wv.x);
                    const float2 w1 = u32_to_f2(wv.y);
                    const float2 w2 = u32_to_f2(wv.z);
                    const float2 w3 = u32_to_f2(wv.w);
                    acc[0] = fmaf(cf_val, w0.x, acc[0]);
                    acc[1] = fmaf(cf_val, w0.y, acc[1]);
                    acc[2] = fmaf(cf_val, w1.x, acc[2]);
                    acc[3] = fmaf(cf_val, w1.y, acc[3]);
                    acc[4] = fmaf(cf_val, w2.x, acc[4]);
                    acc[5] = fmaf(cf_val, w2.y, acc[5]);
                    acc[6] = fmaf(cf_val, w3.x, acc[6]);
                    acc[7] = fmaf(cf_val, w3.y, acc[7]);
                };
                auto fma_wcf_u4 = [&](int f_base, uint4 cfu) {
                    const float2 c0 = u32_to_f2(cfu.x);
                    const float2 c1 = u32_to_f2(cfu.y);
                    const float2 c2 = u32_to_f2(cfu.z);
                    const float2 c3 = u32_to_f2(cfu.w);
                    fma_wcf_row(f_base + 0, c0.x);
                    fma_wcf_row(f_base + 1, c0.y);
                    fma_wcf_row(f_base + 2, c1.x);
                    fma_wcf_row(f_base + 3, c1.y);
                    fma_wcf_row(f_base + 4, c2.x);
                    fma_wcf_row(f_base + 5, c2.y);
                    fma_wcf_row(f_base + 6, c3.x);
                    fma_wcf_row(f_base + 7, c3.y);
                };
                fma_wcf_u4(0, __ldg(cfp));
                fma_wcf_u4(8, __ldg(cfp + 1));
            }
        }

        if (want_pre) {
            Bf16* dst_pre = v.h_pre_out + crow * 256U;
            ptx::st_global_v4_u32(
                dst_pre + col,
                make_uint4(
                    f2_to_u32(acc[0], acc[1]),
                    f2_to_u32(acc[2], acc[3]),
                    f2_to_u32(acc[4], acc[5]),
                    f2_to_u32(acc[6], acc[7])
                )
            );
        }
        Bf16* dst_act = v.h_act_out + crow * 256U;
        ptx::st_global_v4_u32(
            dst_act + col,
            make_uint4(
                f2_to_u32(siluf_fast_gh200(acc[0]), siluf_fast_gh200(acc[1])),
                f2_to_u32(siluf_fast_gh200(acc[2]), siluf_fast_gh200(acc[3])),
                f2_to_u32(siluf_fast_gh200(acc[4]), siluf_fast_gh200(acc[5])),
                f2_to_u32(siluf_fast_gh200(acc[6]), siluf_fast_gh200(acc[7]))
            )
        );
    }
}

// 3A. Vectorized 100%-Active-Lane Exact W=384 EditScorer Forward (GH200)
//     4 warps/CTA (1 warp/candidate, 32 lanes x (uint4 + uint2) = 384 exact):
//     0% idle threads (vs 62.5% in generic!), 0 intra-warp divergence, STACK: 0!
template <bool kHasV73>
__global__ void __launch_bounds__(128, kHasV73 ? 4 : 6) v72_edit_scorer_fwd_gh200_w384_kernel(
    EditScorerV72Config cfg,
    EditScorerV72FwdViews v
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= cfg.batch) {
        return;
    }
    const int lc = static_cast<int>(v.legal_count[b]);
    if (lc <= 0) {
        return;
    }
    const Sz off = static_cast<Sz>(v.offsets[b]);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..3
    const int lane = tid & 31;  // 0..31
    const int col_u4 = lane * 8;  // 0..248 (covers 0..255)
    const int col_u2 = 256 + lane * 4;  // 256..380 (covers 256..383)

    float base_f[12]{};
    add_vec12_bf16(base_f, v.glob_proj + static_cast<Sz>(b) * 384U, col_u4, col_u2);
    add_vec12_bf16(base_f, v.b_scorer, col_u4, col_u2);
    if constexpr (kHasV73) {
        if (v.hero_seat_proj != nullptr) {
            add_vec12_bf16(base_f, v.hero_seat_proj + static_cast<Sz>(b) * 384U, col_u4, col_u2);
        }
    }

    const Bf16* tp_b = v.tile_prim + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * 384U;
    const Bf16* te_b = v.tile_edit + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * 384U;
    const Bf16* sp_b = v.seat_proj + static_cast<Sz>(b) * static_cast<Sz>(kV72SeatTokens) * 384U;

    for (int k = warp; k < lc; k += 4) {
        const Sz crow = off + static_cast<Sz>(k);
        const DecodedDescGh200 d = decode_desc_gh200(v.desc_i8 + crow * kV72ActionDescWidth);

        float acc[12];
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            acc[i] = base_f[i];
        }

        const Bf16* pri_p = d.pri_ok ? (tp_b + static_cast<Sz>(d.pri) * 384U) : v.null_prim;
        const Bf16* src_p = d.src_ok ? (sp_b + static_cast<Sz>(d.src) * 384U) : v.null_seat;
        add_vec12_bf16(acc, pri_p, col_u4, col_u2);
        add_vec12_bf16(acc, src_p, col_u4, col_u2);
        add_vec12_bf16(acc, v.kind_emb + static_cast<Sz>(d.kind) * 384U, col_u4, col_u2);

        U32 mask = d.scal_mask;
        while (mask != 0U) {
            const int bit = __ffs(static_cast<int>(mask)) - 1;
            mask &= (mask - 1U);
            add_vec12_bf16(acc, v.scal_emb + static_cast<Sz>(bit) * 384U, col_u4, col_u2);
        }

        for (int u = 0; u < d.uniq_cnt; ++u) {
            const unsigned int uu = static_cast<unsigned int>(u);
            const int f = static_cast<int>((d.uniq_face_pack >> (uu * 8U)) & 0xFFU);
            const int cn = static_cast<int>((d.uniq_n_pack >> (uu * 2U)) & 3U);
            add_vec12_bf16(acc, te_b + static_cast<Sz>(f) * 384U, col_u4, col_u2);
            add_vec12_bf16(acc, v.edit_cnt_emb + static_cast<Sz>(cn) * 384U, col_u4, col_u2);
            if (((d.uniq_red_mask >> uu) & 1U) != 0U) {
                add_vec12_bf16(acc, v.edit_red_emb, col_u4, col_u2);
            }
        }

        if constexpr (kHasV73) {
            if (v.chi_geom_emb != nullptr && d.chi_geom >= 0) {
                add_vec12_bf16(
                    acc,
                    v.chi_geom_emb + static_cast<Sz>(d.chi_geom) * 384U,
                    col_u4,
                    col_u2
                );
            }
            if (v.w_cand_feat != nullptr && v.cand_feat_bf16 != nullptr) {
                const auto* cfp = reinterpret_cast<const uint4*>(v.cand_feat_bf16 + crow * 16U);
                const uint4 cf0 = __ldg(cfp);
                const uint4 cf1 = __ldg(cfp + 1);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[i] +=
                        dot_cf16_bf16(cf0, cf1, v.w_cand_feat + static_cast<Sz>(col_u4 + i) * 16U);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[8 + i] +=
                        dot_cf16_bf16(cf0, cf1, v.w_cand_feat + static_cast<Sz>(col_u2 + i) * 16U);
                }
            }
        }

        Bf16* dst_pre = v.h_pre_out + crow * 384U;
        Bf16* dst_act = v.h_act_out + crow * 384U;
        ptx::st_global_v4_u32(
            dst_pre + col_u4,
            make_uint4(
                f2_to_u32(acc[0], acc[1]),
                f2_to_u32(acc[2], acc[3]),
                f2_to_u32(acc[4], acc[5]),
                f2_to_u32(acc[6], acc[7])
            )
        );
        *reinterpret_cast<uint2*>(dst_pre + col_u2) =
            make_uint2(f2_to_u32(acc[8], acc[9]), f2_to_u32(acc[10], acc[11]));

        ptx::st_global_v4_u32(
            dst_act + col_u4,
            make_uint4(
                f2_to_u32(siluf_fast_gh200(acc[0]), siluf_fast_gh200(acc[1])),
                f2_to_u32(siluf_fast_gh200(acc[2]), siluf_fast_gh200(acc[3])),
                f2_to_u32(siluf_fast_gh200(acc[4]), siluf_fast_gh200(acc[5])),
                f2_to_u32(siluf_fast_gh200(acc[6]), siluf_fast_gh200(acc[7]))
            )
        );
        *reinterpret_cast<uint2*>(dst_act + col_u2) = make_uint2(
            f2_to_u32(siluf_fast_gh200(acc[8]), siluf_fast_gh200(acc[9])),
            f2_to_u32(siluf_fast_gh200(acc[10]), siluf_fast_gh200(acc[11]))
        );
    }
}

__device__ __forceinline__ void f4_accum(float* dst, float4 add) noexcept {
    const float4 cur = *reinterpret_cast<const float4*>(dst);
    *reinterpret_cast<float4*>(dst) =
        make_float4(cur.x + add.x, cur.y + add.y, cur.z + add.z, cur.w + add.w);
}

template <bool kHasCandFeat>
__global__ void __launch_bounds__(32, 8) v72_edit_scorer_bwd_gh200_kernel(
    EditScorerV72Config cfg,
    EditScorerV72BwdViews v
) {
    constexpr int kTblRows = 38;  // 35 v7.2 rows + 3 chi_geom_emb rows
    alignas(16) __shared__ float4 s_tbl[kTblRows][32];  // 19,456 B (0 bank conflicts via float4!)
    alignas(16) __shared__ float4
        s_dw_cf[kHasCandFeat ? 16 : 1][kHasCandFeat ? 32 : 1];  // +8,192 B when v7.3 cand_feat

    const int lane = static_cast<int>(threadIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 128 + lane * 4;
    if (col >= cfg.width) {
        return;
    }
    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
    for (int r = 0; r < kTblRows; ++r) {
        s_tbl[r][lane] = z4;
    }
    if constexpr (kHasCandFeat) {
#pragma unroll
        for (int f = 0; f < 16; ++f) {
            s_dw_cf[f][lane] = z4;
        }
    }

    auto add_tbl = [&](int r, float4 dp) {
        float4 cur = s_tbl[r][lane];
        cur.x += dp.x;
        cur.y += dp.y;
        cur.z += dp.z;
        cur.w += dp.w;
        s_tbl[r][lane] = cur;
    };

    const Sz w = static_cast<Sz>(cfg.width);
    const int stride_b = static_cast<int>(gridDim.x);
    for (int b = static_cast<int>(blockIdx.x); b < cfg.batch; b += stride_b) {
        const Sz off = static_cast<Sz>(v.offsets[b]);
        const int lc = static_cast<int>(v.legal_count[b]);
        if (lc <= 0) {
            continue;
        }
        float4 dg_b = z4;
        float* dtp_b =
            v.d_tile_prim_f32_io + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * w + col;
        float* dte_b =
            v.d_tile_edit_f32_io + static_cast<Sz>(b) * static_cast<Sz>(kV72TileFaces) * w + col;
        float* dsp_b =
            v.d_seat_proj_f32_io + static_cast<Sz>(b) * static_cast<Sz>(kV72SeatTokens) * w + col;

        for (int k = 0; k < lc; ++k) {
            const Sz crow = off + static_cast<Sz>(k);
            const DecodedDescGh200 d = decode_desc_gh200(v.desc_i8 + crow * kV72ActionDescWidth);
            const uint2 pre_u = *reinterpret_cast<const uint2*>(v.h_pre + crow * w + col);
            const uint2 da_u = *reinterpret_cast<const uint2*>(v.d_h_act + crow * w + col);
            const float2 p0 = u32_to_f2(pre_u.x);
            const float2 p1 = u32_to_f2(pre_u.y);
            const float2 a0 = u32_to_f2(da_u.x);
            const float2 a1 = u32_to_f2(da_u.y);
            const float4 dp = make_float4(
                a0.x * dsilu_fast(p0.x),
                a0.y * dsilu_fast(p0.y),
                a1.x * dsilu_fast(p1.x),
                a1.y * dsilu_fast(p1.y)
            );

            dg_b.x += dp.x;
            dg_b.y += dp.y;
            dg_b.z += dp.z;
            dg_b.w += dp.w;
            if (d.pri_ok) {
                f4_accum(dtp_b + static_cast<Sz>(d.pri) * w, dp);
            } else {
                add_tbl(27, dp);
            }
            if (d.src_ok) {
                f4_accum(dsp_b + static_cast<Sz>(d.src) * w, dp);
            } else {
                add_tbl(28, dp);
            }
            add_tbl(d.kind, dp);

            U32 mask = d.scal_mask;
            while (mask != 0U) {
                const int bit = __ffs(static_cast<int>(mask)) - 1;
                mask &= (mask - 1U);
                add_tbl(13 + bit, dp);
            }
            for (int u = 0; u < d.uniq_cnt; ++u) {
                const unsigned int uu = static_cast<unsigned int>(u);
                const int f = static_cast<int>((d.uniq_face_pack >> (uu * 8U)) & 0xFFU);
                const int cn = static_cast<int>((d.uniq_n_pack >> (uu * 2U)) & 3U);
                f4_accum(dte_b + static_cast<Sz>(f) * w, dp);
                add_tbl(29 + cn, dp);
                if (((d.uniq_red_mask >> uu) & 1U) != 0U) {
                    add_tbl(33, dp);
                }
            }
            add_tbl(34, dp);
            if (d.chi_geom >= 0) {
                add_tbl(35 + d.chi_geom, dp);
            }
            if constexpr (kHasCandFeat) {
                const auto* cfp = reinterpret_cast<const uint4*>(v.cand_feat_bf16 + crow * 16U);
                const uint4 cf0 = __ldg(cfp);
                const uint4 cf1 = __ldg(cfp + 1);
                auto acc_cf_pair = [&](int f0, U32 u) {
                    const float2 fv = u32_to_f2(u);
                    float4 c0 = s_dw_cf[f0][lane];
                    c0.x = fmaf(dp.x, fv.x, c0.x);
                    c0.y = fmaf(dp.y, fv.x, c0.y);
                    c0.z = fmaf(dp.z, fv.x, c0.z);
                    c0.w = fmaf(dp.w, fv.x, c0.w);
                    s_dw_cf[f0][lane] = c0;
                    float4 c1 = s_dw_cf[f0 + 1][lane];
                    c1.x = fmaf(dp.x, fv.y, c1.x);
                    c1.y = fmaf(dp.y, fv.y, c1.y);
                    c1.z = fmaf(dp.z, fv.y, c1.z);
                    c1.w = fmaf(dp.w, fv.y, c1.w);
                    s_dw_cf[f0 + 1][lane] = c1;
                };
                acc_cf_pair(0, cf0.x);
                acc_cf_pair(2, cf0.y);
                acc_cf_pair(4, cf0.z);
                acc_cf_pair(6, cf0.w);
                acc_cf_pair(8, cf1.x);
                acc_cf_pair(10, cf1.y);
                acc_cf_pair(12, cf1.z);
                acc_cf_pair(14, cf1.w);
            }
        }
        f4_accum(v.d_glob_proj_f32_io + static_cast<Sz>(b) * w + col, dg_b);
        if (v.d_hero_seat_proj_f32_io != nullptr) {
            f4_accum(v.d_hero_seat_proj_f32_io + static_cast<Sz>(b) * w + col, dg_b);
        }
    }

    auto flush_row = [&](float* dst, int r) {
        const float4 t = s_tbl[r][lane];
        if (dst != nullptr && (t.x != 0.0F || t.y != 0.0F || t.z != 0.0F || t.w != 0.0F)) {
            ptx::red_global_add_v4_f32(dst, t.x, t.y, t.z, t.w);
        }
    };
    if (v.d_kind_emb_f32_io != nullptr) {
        for (int k = 0; k < kV72ActionKindCount; ++k) {
            flush_row(v.d_kind_emb_f32_io + static_cast<Sz>(k) * w + col, k);
        }
    }
    if (v.d_scal_emb_f32_io != nullptr) {
        for (int s = 0; s < kV72ScalarFlagCount; ++s) {
            flush_row(v.d_scal_emb_f32_io + static_cast<Sz>(s) * w + col, 13 + s);
        }
    }
    flush_row(v.d_null_prim_f32_io ? (v.d_null_prim_f32_io + col) : nullptr, 27);
    flush_row(v.d_null_seat_f32_io ? (v.d_null_seat_f32_io + col) : nullptr, 28);
    if (v.d_edit_cnt_emb_f32_io != nullptr) {
        for (int c = 0; c < 4; ++c) {
            flush_row(v.d_edit_cnt_emb_f32_io + static_cast<Sz>(c) * w + col, 29 + c);
        }
    }
    flush_row(v.d_edit_red_emb_f32_io ? (v.d_edit_red_emb_f32_io + col) : nullptr, 33);
    flush_row(v.d_b_scorer_f32_io ? (v.d_b_scorer_f32_io + col) : nullptr, 34);
    if (v.d_chi_geom_emb_f32_io != nullptr) {
        for (int g = 0; g < 3; ++g) {
            flush_row(v.d_chi_geom_emb_f32_io + static_cast<Sz>(g) * w + col, 35 + g);
        }
    }
    if constexpr (kHasCandFeat) {
        auto red_if = [](float* dst, float a, float b, float c, float d) {
            if (a != 0.0F || b != 0.0F || c != 0.0F || d != 0.0F) {
                ptx::red_global_add_v4_f32(dst, a, b, c, d);
            }
        };
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int f0 = g * 4;
            const float4 a = s_dw_cf[f0 + 0][lane];
            const float4 b = s_dw_cf[f0 + 1][lane];
            const float4 c = s_dw_cf[f0 + 2][lane];
            const float4 d = s_dw_cf[f0 + 3][lane];
            red_if(
                v.d_w_cand_feat_f32_io + static_cast<Sz>(col + 0) * 16U + f0,
                a.x,
                b.x,
                c.x,
                d.x
            );
            red_if(
                v.d_w_cand_feat_f32_io + static_cast<Sz>(col + 1) * 16U + f0,
                a.y,
                b.y,
                c.y,
                d.y
            );
            red_if(
                v.d_w_cand_feat_f32_io + static_cast<Sz>(col + 2) * 16U + f0,
                a.z,
                b.z,
                c.z,
                d.z
            );
            red_if(
                v.d_w_cand_feat_f32_io + static_cast<Sz>(col + 3) * 16U + f0,
                a.w,
                b.w,
                c.w,
                d.w
            );
        }
    }
}

void ensure_edit_bwd_smem_carveout_gh200(cudaStream_t stream) noexcept {
    static std::atomic<std::uint64_t> done_mask{0ULL};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return;
    }
    const std::uint64_t bit = std::uint64_t{1U} << static_cast<unsigned int>(dev);
    if ((done_mask.load(std::memory_order_relaxed) & bit) != 0ULL) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return;
    }
    // 100% Hopper SMEM carveout (228 KiB) fits 8 CTAs/SM of 27 KiB v7.3 edit_scorer_bwd.
    if (cudaFuncSetAttribute(
            v72_edit_scorer_bwd_gh200_kernel<true>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            100
        ) == cudaSuccess) {
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    } else {
        (void)cudaGetLastError();
    }
}

// 4. Vectorized 128-bit Hopper SiLU + Bias Backward (W=384 & General W%8==0)
//    Replaces scalar 1-BF16/thread kernel with coalesced uint4 loads,
//    st.global.v4.u32 stores, and 1 red.global.v4.f32 per CTA (STACK: 0!).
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

// 4A. Vectorized 128-bit 4-Row/CTA SiLU + Bias Backward specialized for cols == 256 (GH200).
//     32 lanes x 1 uint4 = 256 exact -> 0% dead warps (eliminates 75% idle threads!),
//     4.1 KiB bank-conflict-free SMEM, red.global.v4.f32 epilogue, STACK: 0!
__global__ void __launch_bounds__(128, 8) v72_silu_bias_bwd_gh200_w256_kernel(
    SiluBiasBwdGh200Config cfg,
    SiluBiasBwdGh200Views v
) {
    __shared__ float s_db[4][8][33];  // 4,224 B, 0 bank conflicts
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..3 (1 warp per row)
    const int lane = tid & 31;  // 0..31 (32 * 8 = 256 exact)

    float db[8]{};
    const int total_w = static_cast<int>(gridDim.x) * 4;
    const int global_w = static_cast<int>(blockIdx.x) * 4 + warp;
    for (int r = global_w; r < cfg.rows; r += total_w) {
        const Sz off = static_cast<Sz>(r) * 256U;
        const uint4 pu = __ldg(reinterpret_cast<const uint4*>(v.pre + off) + lane);
        const uint4 du = __ldg(reinterpret_cast<const uint4*>(v.d_act + off) + lane);
        ptx::st_global_v4_u32(v.d_pre_out + off + lane * 8, silu_bwd_u4_accum(pu, du, db));
    }

    if (v.d_bias_f32_io != nullptr) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            s_db[warp][k][lane] = db[k];
        }
        __syncthreads();
        if (tid < 64) {
            const int j0 = tid * 4;
            const int idx = j0 >> 3;
            const int k0 = j0 & 7;
            const float t0 =
                s_db[0][k0][idx] + s_db[1][k0][idx] + s_db[2][k0][idx] + s_db[3][k0][idx];
            const float t1 = s_db[0][k0 + 1][idx] + s_db[1][k0 + 1][idx] + s_db[2][k0 + 1][idx] +
                s_db[3][k0 + 1][idx];
            const float t2 = s_db[0][k0 + 2][idx] + s_db[1][k0 + 2][idx] + s_db[2][k0 + 2][idx] +
                s_db[3][k0 + 2][idx];
            const float t3 = s_db[0][k0 + 3][idx] + s_db[1][k0 + 3][idx] + s_db[2][k0 + 3][idx] +
                s_db[3][k0 + 3][idx];
            ptx::red_global_add_v4_f32(v.d_bias_f32_io + j0, t0, t1, t2, t3);
        }
    }
}

__global__ void __launch_bounds__(128, 5) v72_silu_bias_bwd_gh200_w384_kernel(
    SiluBiasBwdGh200Config cfg,
    SiluBiasBwdGh200Views v
) {
    __shared__ float s_db[8][8][50];  // 12.8 KB, 0 bank conflicts
    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;  // 0..7
    const int hl = tid & 15;  // 0..15

    float db0[8]{};
    float db1[8]{};
    float db2[8]{};

    const int total_hw = static_cast<int>(gridDim.x) * 8;
    const int global_hw = static_cast<int>(blockIdx.x) * 8 + hw;
    for (int r = global_hw; r < cfg.rows; r += total_hw) {
        const Sz off = static_cast<Sz>(r) * 384U;
        const auto* pre8 = reinterpret_cast<const uint4*>(v.pre + off);
        const auto* da8 = reinterpret_cast<const uint4*>(v.d_act + off);
        Bf16* dst = v.d_pre_out + off;

        const uint4 o0 = silu_bwd_u4_accum(__ldg(pre8 + hl), __ldg(da8 + hl), db0);
        const uint4 o1 = silu_bwd_u4_accum(__ldg(pre8 + hl + 16), __ldg(da8 + hl + 16), db1);
        const uint4 o2 = silu_bwd_u4_accum(__ldg(pre8 + hl + 32), __ldg(da8 + hl + 32), db2);
        ptx::st_global_v4_u32(dst + hl * 8, o0);
        ptx::st_global_v4_u32(dst + (hl + 16) * 8, o1);
        ptx::st_global_v4_u32(dst + (hl + 32) * 8, o2);
    }

    if (v.d_bias_f32_io != nullptr) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            s_db[hw][k][hl] = db0[k];
            s_db[hw][k][hl + 16] = db1[k];
            s_db[hw][k][hl + 32] = db2[k];
        }
        __syncthreads();
        if (tid < 96) {
            const int j0 = tid * 4;
            const int idx = j0 >> 3;
            const int k0 = j0 & 7;
            float t0 = 0.0F;
            float t1 = 0.0F;
            float t2 = 0.0F;
            float t3 = 0.0F;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                t0 += s_db[w][k0][idx];
                t1 += s_db[w][k0 + 1][idx];
                t2 += s_db[w][k0 + 2][idx];
                t3 += s_db[w][k0 + 3][idx];
            }
            ptx::red_global_add_v4_f32(v.d_bias_f32_io + j0, t0, t1, t2, t3);
        }
    }
}

__global__ void __launch_bounds__(128, 6) v72_silu_bias_bwd_gh200_kernel(
    SiluBiasBwdGh200Config cfg,
    SiluBiasBwdGh200Views v
) {
    const int cols8 = cfg.cols >> 3;
    const int c8 = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (c8 >= cols8) {
        return;
    }
    const Sz cs = static_cast<Sz>(cfg.cols);
    float db[8]{};
    for (int r = static_cast<int>(blockIdx.y); r < cfg.rows; r += static_cast<int>(gridDim.y)) {
        const Sz off = static_cast<Sz>(r) * cs;
        const uint4 pu = __ldg(reinterpret_cast<const uint4*>(v.pre + off) + c8);
        const uint4 du = __ldg(reinterpret_cast<const uint4*>(v.d_act + off) + c8);
        ptx::st_global_v4_u32(v.d_pre_out + off + c8 * 8, silu_bwd_u4_accum(pu, du, db));
    }
    if (v.d_bias_f32_io != nullptr) {
        ptx::red_global_add_v4_f32(v.d_bias_f32_io + c8 * 8, db[0], db[1], db[2], db[3]);
        ptx::red_global_add_v4_f32(v.d_bias_f32_io + c8 * 8 + 4, db[4], db[5], db[6], db[7]);
    }
}

}  // namespace

bool try_launch_v72_edit_scorer_fwd_gh200(
    const EditScorerV72Config& cfg,
    const EditScorerV72FwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return true;
    }
    if ((cfg.width != 256 && cfg.width != 384) || v.h_act_out == nullptr ||
        (cfg.width == 384 && v.h_pre_out == nullptr) || !ptx::al16(v.tile_prim) ||
        !ptx::al16(v.tile_edit) || !ptx::al16(v.seat_proj) || !ptx::al16(v.glob_proj) ||
        !ptx::al16(v.hero_seat_proj) || !ptx::al16(v.kind_emb) || !ptx::al16(v.scal_emb) ||
        !ptx::al16(v.null_prim) || !ptx::al16(v.null_seat) || !ptx::al16(v.edit_cnt_emb) ||
        !ptx::al16(v.edit_red_emb) || !ptx::al16(v.chi_geom_emb) || !ptx::al16(v.w_cand_feat) ||
        !ptx::al16(v.cand_feat_bf16) || !ptx::al16(v.b_scorer) || !ptx::al16(v.h_pre_out) ||
        !ptx::al16(v.h_act_out)) {
        return false;
    }
    const bool has_v73 =
        (v.hero_seat_proj != nullptr || v.chi_geom_emb != nullptr ||
         (v.w_cand_feat != nullptr && v.cand_feat_bf16 != nullptr));
    const unsigned int blocks = static_cast<unsigned int>(cfg.batch);
    if (cfg.width == 256) {
        if (has_v73) {
            v72_edit_scorer_fwd_gh200_w256_kernel<true><<<blocks, 128U, 0U, stream>>>(cfg, v);
        } else {
            v72_edit_scorer_fwd_gh200_w256_kernel<false><<<blocks, 128U, 0U, stream>>>(cfg, v);
        }
        ptx::check_cuda(cudaGetLastError(), "v72_edit_scorer_fwd_gh200_w256");
        return true;
    }
    if (has_v73) {
        v72_edit_scorer_fwd_gh200_w384_kernel<true><<<blocks, 128U, 0U, stream>>>(cfg, v);
    } else {
        v72_edit_scorer_fwd_gh200_w384_kernel<false><<<blocks, 128U, 0U, stream>>>(cfg, v);
    }
    ptx::check_cuda(cudaGetLastError(), "v72_edit_scorer_fwd_gh200_w384");
    return true;
}

bool try_launch_v72_edit_scorer_bwd_gh200(
    const EditScorerV72Config& cfg,
    const EditScorerV72BwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return true;
    }
    if (cfg.width <= 0 || (cfg.width & 3) != 0 || v.h_pre == nullptr || v.d_h_act == nullptr ||
        !ptx::al8(v.h_pre) || !ptx::al8(v.d_h_act) || !ptx::al16(v.d_tile_prim_f32_io) ||
        !ptx::al16(v.d_tile_edit_f32_io) || !ptx::al16(v.d_seat_proj_f32_io) ||
        !ptx::al16(v.d_glob_proj_f32_io) || !ptx::al16(v.d_hero_seat_proj_f32_io) ||
        !ptx::al16(v.d_kind_emb_f32_io) || !ptx::al16(v.d_scal_emb_f32_io) ||
        !ptx::al16(v.d_null_prim_f32_io) || !ptx::al16(v.d_null_seat_f32_io) ||
        !ptx::al16(v.d_edit_cnt_emb_f32_io) || !ptx::al16(v.d_edit_red_emb_f32_io) ||
        !ptx::al16(v.d_chi_geom_emb_f32_io) || !ptx::al16(v.d_w_cand_feat_f32_io) ||
        !ptx::al16(v.cand_feat_bf16) || !ptx::al16(v.d_b_scorer_f32_io)) {
        return false;
    }
    const bool has_cf = (v.d_w_cand_feat_f32_io != nullptr && v.cand_feat_bf16 != nullptr);
    const unsigned int gy = static_cast<unsigned int>((cfg.width + 127) / 128);
    const int sm = ptx::query_cur_sm_count();
    const int max_gx = std::max(1, (sm * 8) / static_cast<int>(gy));  // 528x2 or 352x3 = 1,056 CTAs
    const unsigned int gx = static_cast<unsigned int>((cfg.batch < max_gx) ? cfg.batch : max_gx);
    if (has_cf) {
        ensure_edit_bwd_smem_carveout_gh200(stream);
        v72_edit_scorer_bwd_gh200_kernel<true><<<dim3(gx, gy, 1U), 32U, 0U, stream>>>(cfg, v);
    } else {
        v72_edit_scorer_bwd_gh200_kernel<false><<<dim3(gx, gy, 1U), 32U, 0U, stream>>>(cfg, v);
    }
    ptx::check_cuda(cudaGetLastError(), "v72_edit_scorer_bwd_gh200");
    return true;
}

bool try_launch_v72_silu_bias_bwd_gh200(
    const SiluBiasBwdGh200Config& cfg,
    const SiluBiasBwdGh200Views& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.cols <= 0) {
        return true;
    }
    if ((cfg.cols & 7) != 0 || v.pre == nullptr || v.d_act == nullptr || v.d_pre_out == nullptr ||
        !ptx::al16(v.pre) || !ptx::al16(v.d_act) || !ptx::al16(v.d_pre_out) ||
        !ptx::al16(v.d_bias_f32_io)) {
        return false;
    }
    const int sm = ptx::query_cur_sm_count();
    if (cfg.cols == 256) {
        const int need = (cfg.rows + 3) / 4;
        const int max_b = sm * 8;
        const unsigned int blocks = static_cast<unsigned int>((need < max_b) ? need : max_b);
        v72_silu_bias_bwd_gh200_w256_kernel<<<blocks, 128U, 0U, stream>>>(cfg, v);
        ptx::check_cuda(cudaGetLastError(), "v72_silu_bias_bwd_gh200_w256");
        return true;
    }
    if (cfg.cols == 384) {
        const int need = (cfg.rows + 7) / 8;
        const int max_b = sm * 5;
        const unsigned int blocks = static_cast<unsigned int>((need < max_b) ? need : max_b);
        v72_silu_bias_bwd_gh200_w384_kernel<<<blocks, 128U, 0U, stream>>>(cfg, v);
        ptx::check_cuda(cudaGetLastError(), "v72_silu_bias_bwd_gh200_w384");
        return true;
    }
    const int cols8 = cfg.cols >> 3;
    const unsigned int gx = static_cast<unsigned int>((cols8 + 127) / 128);
    const int max_gy = std::max(1, (sm * 6) / static_cast<int>(gx));
    const unsigned int gy = static_cast<unsigned int>((cfg.rows < max_gy) ? cfg.rows : max_gy);
    v72_silu_bias_bwd_gh200_kernel<<<dim3(gx, gy, 1U), 128U, 0U, stream>>>(cfg, v);
    ptx::check_cuda(cudaGetLastError(), "v72_silu_bias_bwd_gh200");
    return true;
}

}  // namespace hydra3::v72::gh200
