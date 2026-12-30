#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "detail/scorer_common.cuh"
#include "hydra3/config.hpp"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

using detail::desc_i8_at;
using detail::from_f32;
using detail::gelu_for;
using detail::to_f32;

struct DecodedDesc {
    int kind;
    int src_raw;
    int pri_raw;
    bool src_ok;
    bool pri_ok;
    std::uint32_t scal_mask;
    std::uint32_t rem_pack;
    std::uint32_t red_mask;
};

__device__ __forceinline__ DecodedDesc decode_desc_i8(uint4 d_raw) {
    DecodedDesc d{};
    d.kind = desc_i8_at(d_raw, 1);
    if (d.kind < 0) {
        d.kind = 0;
    } else if (d.kind >= kActionKindCount) {
        d.kind = kActionKindCount - 1;
    }
    d.src_raw = desc_i8_at(d_raw, 2);
    d.src_ok = (d.src_raw >= 0 && d.src_raw < kSeatTokens);
    d.pri_raw = desc_i8_at(d_raw, 3);
    d.pri_ok = (d.pri_raw >= 0 && d.pri_raw < kTileFaces);
    unsigned int sm = ((d.pri_ok && desc_i8_at(d_raw, 4) > 0) ? 1U : 0U) |
        ((desc_i8_at(d_raw, 5) > 0) ? 2U : 0U) | ((desc_i8_at(d_raw, 6) > 0) ? 4U : 0U) |
        ((desc_i8_at(d_raw, 15) > 0) ? 8U : 0U) | (d.src_ok ? 16U : 0U) | (d.pri_ok ? 32U : 0U);
    d.rem_pack = 0U;
    d.red_mask = 0U;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int rr = desc_i8_at(d_raw, 7 + j);
        const bool rok = (rr >= 0 && rr < kTileFaces);
        const unsigned int ju = static_cast<unsigned int>(j);
        d.rem_pack |= (rok ? static_cast<std::uint32_t>(rr) : 0xFFU) << (ju * 8U);
        if (rok) {
            sm |= 1U << (6U + ju);
            if (desc_i8_at(d_raw, 11 + j) > 0) {
                d.red_mask |= (1U << ju);
                sm |= 1U << (10U + ju);
            }
        }
    }
    d.scal_mask = sm;
    return d;
}

struct EditFace {
    int f;
    float bc, br, ac, ar;
};

__device__ __forceinline__ bool next_unique_edit_face(
    const DecodedDesc& d,
    int i,
    const float* s_own_cnt,
    const float* s_own_red,
    EditFace& out
) {
    const std::uint32_t f_u = (d.rem_pack >> (static_cast<unsigned int>(i) * 8U)) & 0xFFU;
    if (f_u == 0xFFU) {
        return false;
    }
    bool dup = false;
    int cnt = 0;
    int rsum = 0;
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
    out.f = static_cast<int>(f_u);
    out.bc = s_own_cnt[out.f];
    out.br = s_own_red[out.f];
    out.ac = fminf(fmaxf(out.bc - static_cast<float>(cnt), 0.0f), static_cast<float>(kMaxOwnCount));
    out.ar = fminf(fmaxf(out.br - static_cast<float>(rsum), 0.0f), 1.0f);
    return true;
}

__device__ __forceinline__ void update_amax_u32(std::uint32_t* dst, float lmax) {
    if (dst != nullptr && isfinite(lmax)) {
        const std::uint32_t u = __float_as_uint(lmax);
        if (u > *dst) {
            atomicMax(dst, u);
        }
    }
}

template <typename T>
__device__ __forceinline__ void load_own_tile_stats(
    const T* tokens,
    int b,
    int tid,
    float* s_own_cnt,
    float* s_own_red
) {
    if (tid < kTileFaces) {
        const std::size_t tok_base =
            (static_cast<std::size_t>(b) * static_cast<std::size_t>(kTokenCount) +
             static_cast<std::size_t>(tid)) *
            static_cast<std::size_t>(kTokenWidth);
        s_own_cnt[tid] =
            fminf(fmaxf(to_f32(tokens[tok_base + 0U]), 0.0f), static_cast<float>(kMaxOwnCount));
        s_own_red[tid] = fminf(fmaxf(to_f32(tokens[tok_base + 1U]), 0.0f), 1.0f);
    }
    __syncthreads();
}

template <typename T>
struct DescFwdArgs {
    const std::int8_t* desc_i8;
    const std::uint32_t* offsets;
    const std::uint8_t* legal_count;
    const T *tokens, *kind_table, *seat_proj, *null_seat_proj, *tile_all, *null_prim;
    const T *global_term, *w_scal_t, *w_count, *w_red, *b_edit;
    T *desc_pre_out, *desc_hidden_out, *delta_hidden_out;
    int width = 0;
    const float* actor_weight = nullptr;
    void* desc_hidden_raw = nullptr;
    void* delta_hidden_raw = nullptr;
    const float* desc_inv_scale = nullptr;
    const float* delta_inv_scale = nullptr;
    std::uint32_t* desc_amax_cur = nullptr;
    std::uint32_t* delta_amax_cur = nullptr;
};

struct F8 {
    float v0, v1, v2, v3, v4, v5, v6, v7;
};

__device__ __forceinline__ void add_u4_bf16(F8& a, uint4 raw) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    a.v0 += f0.x;
    a.v1 += f0.y;
    a.v2 += f1.x;
    a.v3 += f1.y;
    a.v4 += f2.x;
    a.v5 += f2.y;
    a.v6 += f3.x;
    a.v7 += f3.y;
}

__device__ __forceinline__ uint4 pack_f8_bf16(const F8& a) {
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(a.v0, a.v1);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(a.v2, a.v3);
    const __nv_bfloat162 p2 = __floats2bfloat162_rn(a.v4, a.v5);
    const __nv_bfloat162 p3 = __floats2bfloat162_rn(a.v6, a.v7);
    return make_uint4(
        *reinterpret_cast<const unsigned int*>(&p0),
        *reinterpret_cast<const unsigned int*>(&p1),
        *reinterpret_cast<const unsigned int*>(&p2),
        *reinterpret_cast<const unsigned int*>(&p3)
    );
}

__device__ __forceinline__ void accum_edit_bf16x2(
    unsigned int tv_w,
    unsigned int be_w,
    unsigned int wc_w,
    unsigned int wr_w,
    const EditFace& ef,
    float& o0,
    float& o1
) {
    const float2 tv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&tv_w));
    const float2 be = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&be_w));
    const float2 wc = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wc_w));
    const float2 wr = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr_w));
    const float b0 = tv.x + be.x;
    const float b1 = tv.y + be.y;
    o0 += gelu_for<__nv_bfloat16>(b0 + ef.ac * wc.x + ef.ar * wr.x) -
        gelu_for<__nv_bfloat16>(b0 + ef.bc * wc.x + ef.br * wr.x);
    o1 += gelu_for<__nv_bfloat16>(b1 + ef.ac * wc.y + ef.ar * wr.y) -
        gelu_for<__nv_bfloat16>(b1 + ef.bc * wc.y + ef.br * wr.y);
}

// Fast BF16 D=128 specialization: 256 threads = 4 candidate groups of 64 threads,
// each thread handling 2 BF16 columns via 4-byte vectorized loads/stores.
template <bool kIsEdit, bool kFp8Out = false>
__global__ void __launch_bounds__(256) fused_desc_edit_fwd_bf16_d128_kernel(
    DescFwdArgs<__nv_bfloat16> a
) {
    constexpr int W = 128;
    constexpr int W2 = 64;
    constexpr int kTileCols2 = kIsEdit ? (3 * W2) : (2 * W2);
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lc = static_cast<int>(a.legal_count[b]);
    if (lc <= 0) {
        return;
    }
    const std::uint32_t row_off = a.offsets[b];
    const int grp = tid >> 6;
    const int c2 = tid & 63;

    if (a.actor_weight != nullptr && a.actor_weight[b] <= 0.0f) {
        if (grp < lc) {
            const __nv_bfloat162 z2 = __floats2bfloat162_rn(0.0f, 0.0f);
            auto* dpre_v = reinterpret_cast<__nv_bfloat162*>(a.desc_pre_out);
            for (int k = grp; k < lc; k += 4) {
                const std::size_t out_idx =
                    (static_cast<std::size_t>(row_off) + static_cast<std::size_t>(k)) * W2 +
                    static_cast<std::size_t>(c2);
                if (dpre_v != nullptr) {
                    dpre_v[out_idx] = z2;
                }
                if constexpr (kFp8Out) {
                    reinterpret_cast<std::uint16_t*>(a.desc_hidden_raw)[out_idx] = 0U;
                    if constexpr (kIsEdit) {
                        reinterpret_cast<std::uint16_t*>(a.delta_hidden_raw)[out_idx] = 0U;
                    }
                } else {
                    reinterpret_cast<__nv_bfloat162*>(a.desc_hidden_raw)[out_idx] = z2;
                    if constexpr (kIsEdit) {
                        reinterpret_cast<__nv_bfloat162*>(a.delta_hidden_raw)[out_idx] = z2;
                    }
                }
            }
        }
        return;
    }

    __shared__ float s_own_cnt[kIsEdit ? kTileFaces : 1];
    __shared__ float s_own_red[kIsEdit ? kTileFaces : 1];
    if constexpr (kIsEdit) {
        load_own_tile_stats(a.tokens, b, tid, s_own_cnt, s_own_red);
    }
    if (grp >= lc) {
        return;
    }

    auto ld2 = [](const __nv_bfloat162* p) -> float2 {
        return __bfloat1622float2(*p);
    };
    const auto* kind_v = reinterpret_cast<const __nv_bfloat162*>(a.kind_table);
    const auto* scal_v = reinterpret_cast<const __nv_bfloat162*>(a.w_scal_t);
    const auto* seat_b = reinterpret_cast<const __nv_bfloat162*>(
        a.seat_proj + static_cast<std::size_t>(b) * static_cast<std::size_t>(kSeatTokens) * W
    );
    const auto* tile_b = reinterpret_cast<const __nv_bfloat162*>(
        a.tile_all +
        static_cast<std::size_t>(b) * static_cast<std::size_t>(kTileFaces) *
            static_cast<std::size_t>(kTileCols2 * 2)
    );
    const float2 g_val =
        ld2(reinterpret_cast<const __nv_bfloat162*>(a.global_term) +
            static_cast<std::size_t>(b) * W2 + static_cast<std::size_t>(c2));
    const float2 ns_val = ld2(reinterpret_cast<const __nv_bfloat162*>(a.null_seat_proj) + c2);
    const float2 np_val = ld2(reinterpret_cast<const __nv_bfloat162*>(a.null_prim) + c2);
    const float2 wc_val = kIsEdit ? ld2(reinterpret_cast<const __nv_bfloat162*>(a.w_count) + c2)
                                  : make_float2(0.0f, 0.0f);
    const float2 wr_val = kIsEdit ? ld2(reinterpret_cast<const __nv_bfloat162*>(a.w_red) + c2)
                                  : make_float2(0.0f, 0.0f);
    const float2 be_val = kIsEdit ? ld2(reinterpret_cast<const __nv_bfloat162*>(a.b_edit) + c2)
                                  : make_float2(0.0f, 0.0f);

    const auto* desc_v = reinterpret_cast<const uint4*>(a.desc_i8);
    auto* dpre_v = reinterpret_cast<__nv_bfloat162*>(a.desc_pre_out);
    const float d_inv_sc = kFp8Out ? *a.desc_inv_scale : 0.0f;
    const float e_inv_sc = (kFp8Out && kIsEdit) ? *a.delta_inv_scale : 0.0f;
    float lmax_desc = 0.0f;
    float lmax_delta = 0.0f;

    for (int k = grp; k < lc; k += 4) {
        const std::size_t r = static_cast<std::size_t>(row_off) + static_cast<std::size_t>(k);
        const DecodedDesc d = decode_desc_i8(desc_v[r]);

        const float2 kv = ld2(kind_v + d.kind * W2 + c2);
        float a0 = g_val.x + kv.x;
        float a1 = g_val.y + kv.y;
        const float2 sv = d.src_ok ? ld2(seat_b + d.src_raw * W2 + c2) : ns_val;
        const float2 pv = d.pri_ok ? ld2(tile_b + d.pri_raw * kTileCols2 + c2) : np_val;
        a0 += sv.x + pv.x;
        a1 += sv.y + pv.y;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::uint32_t fj = (d.rem_pack >> (static_cast<unsigned int>(j) * 8U)) & 0xFFU;
            if (fj != 0xFFU) {
                const float2 rv = ld2(tile_b + static_cast<int>(fj) * kTileCols2 + W2 + c2);
                a0 += rv.x;
                a1 += rv.y;
            }
        }
#pragma unroll
        for (int s = 0; s < 14; ++s) {
            if ((d.scal_mask & (1U << static_cast<unsigned int>(s))) != 0U) {
                const float2 sv_s = ld2(scal_v + s * W2 + c2);
                a0 += sv_s.x;
                a1 += sv_s.y;
            }
        }

        const std::size_t out_idx = r * W2 + static_cast<std::size_t>(c2);
        if (dpre_v != nullptr) {
            dpre_v[out_idx] = __floats2bfloat162_rn(a0, a1);
        }
        const float g0 = gelu_for<__nv_bfloat16>(a0);
        const float g1 = gelu_for<__nv_bfloat16>(a1);
        if constexpr (kFp8Out) {
            lmax_desc = fmaxf(lmax_desc, fmaxf(fabsf(g0), fabsf(g1)));
            const __nv_fp8x2_e4m3 p(make_float2(g0 * d_inv_sc, g1 * d_inv_sc));
            reinterpret_cast<std::uint16_t*>(a.desc_hidden_raw)[out_idx] = p.__x;
        } else {
            reinterpret_cast<__nv_bfloat162*>(a.desc_hidden_raw)[out_idx] =
                __floats2bfloat162_rn(g0, g1);
        }

        if constexpr (kIsEdit) {
            float e0 = 0.0f;
            float e1 = 0.0f;
#pragma unroll 1
            for (int i = 0; i < 4; ++i) {
                EditFace ef{};
                if (!next_unique_edit_face(d, i, s_own_cnt, s_own_red, ef)) {
                    continue;
                }
                const float2 tv = ld2(tile_b + ef.f * kTileCols2 + 2 * W2 + c2);
                const float base0 = tv.x + be_val.x;
                const float base1 = tv.y + be_val.y;
                e0 += gelu_for<__nv_bfloat16>(base0 + ef.ac * wc_val.x + ef.ar * wr_val.x) -
                    gelu_for<__nv_bfloat16>(base0 + ef.bc * wc_val.x + ef.br * wr_val.x);
                e1 += gelu_for<__nv_bfloat16>(base1 + ef.ac * wc_val.y + ef.ar * wr_val.y) -
                    gelu_for<__nv_bfloat16>(base1 + ef.bc * wc_val.y + ef.br * wr_val.y);
            }
            if constexpr (kFp8Out) {
                lmax_delta = fmaxf(lmax_delta, fmaxf(fabsf(e0), fabsf(e1)));
                const __nv_fp8x2_e4m3 p(make_float2(e0 * e_inv_sc, e1 * e_inv_sc));
                reinterpret_cast<std::uint16_t*>(a.delta_hidden_raw)[out_idx] = p.__x;
            } else {
                reinterpret_cast<__nv_bfloat162*>(a.delta_hidden_raw)[out_idx] =
                    __floats2bfloat162_rn(e0, e1);
            }
        }
    }

    if constexpr (kFp8Out) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lmax_desc = fmaxf(lmax_desc, __shfl_xor_sync(0xFFFFFFFFU, lmax_desc, off));
            if constexpr (kIsEdit) {
                lmax_delta = fmaxf(lmax_delta, __shfl_xor_sync(0xFFFFFFFFU, lmax_delta, off));
            }
        }
        if ((tid & 31) == 0) {
            update_amax_u32(a.desc_amax_cur, lmax_desc);
            if constexpr (kIsEdit) {
                update_amax_u32(a.delta_amax_cur, lmax_delta);
            }
        }
    }
}

// Fast BF16 W=512 specialization: 256 threads = 4 candidate groups of 64 threads,
// each thread handling 8 contiguous BF16 columns via 16-byte uint4 loads/stores.
template <bool kIsEdit>
__global__ void __launch_bounds__(256) fused_desc_edit_fwd_bf16_w512_kernel(
    DescFwdArgs<__nv_bfloat16> a
) {
    constexpr int W = 512;
    constexpr int W8 = 64;
    constexpr int kTileCols8 = kIsEdit ? (3 * W8) : (2 * W8);
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lc = static_cast<int>(a.legal_count[b]);
    if (lc <= 0) {
        return;
    }
    const std::uint32_t row_off = a.offsets[b];
    const int grp = tid >> 6;
    const int c8 = tid & 63;

    auto* dpre_u4 = reinterpret_cast<uint4*>(a.desc_pre_out);
    auto* dhid_u4 = reinterpret_cast<uint4*>(a.desc_hidden_out);
    auto* dlta_u4 = reinterpret_cast<uint4*>(a.delta_hidden_out);

    if (a.actor_weight != nullptr && a.actor_weight[b] <= 0.0f) {
        if (grp < lc) {
            const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
            for (int k = grp; k < lc; k += 4) {
                const std::size_t out_idx =
                    (static_cast<std::size_t>(row_off) + static_cast<std::size_t>(k)) * W8 +
                    static_cast<std::size_t>(c8);
                if (dpre_u4 != nullptr) {
                    dpre_u4[out_idx] = z4;
                }
                dhid_u4[out_idx] = z4;
                if constexpr (kIsEdit) {
                    dlta_u4[out_idx] = z4;
                }
            }
        }
        return;
    }

    __shared__ float s_own_cnt[kIsEdit ? kTileFaces : 1];
    __shared__ float s_own_red[kIsEdit ? kTileFaces : 1];
    if constexpr (kIsEdit) {
        load_own_tile_stats(a.tokens, b, tid, s_own_cnt, s_own_red);
    }
    if (grp >= lc) {
        return;
    }

    const auto* kind_u4 = reinterpret_cast<const uint4*>(a.kind_table);
    const auto* ns_u4 = reinterpret_cast<const uint4*>(a.null_seat_proj);
    const auto* np_u4 = reinterpret_cast<const uint4*>(a.null_prim);
    const auto* scal_u4 = reinterpret_cast<const uint4*>(a.w_scal_t);
    const auto* seat_b = reinterpret_cast<const uint4*>(
        a.seat_proj + static_cast<std::size_t>(b) * static_cast<std::size_t>(kSeatTokens) * W
    );
    const auto* tile_b = reinterpret_cast<const uint4*>(
        a.tile_all +
        static_cast<std::size_t>(b) * static_cast<std::size_t>(kTileFaces) *
            static_cast<std::size_t>(kTileCols8 * 8)
    );
    const uint4 g_raw = __ldg(
        reinterpret_cast<const uint4*>(a.global_term) + static_cast<std::size_t>(b) * W8 +
        static_cast<std::size_t>(c8)
    );
    const auto* desc_v = reinterpret_cast<const uint4*>(a.desc_i8);

    for (int k = grp; k < lc; k += 4) {
        const std::size_t r = static_cast<std::size_t>(row_off) + static_cast<std::size_t>(k);
        const DecodedDesc d = decode_desc_i8(desc_v[r]);

        F8 acc{};
        add_u4_bf16(acc, g_raw);
        add_u4_bf16(acc, __ldg(kind_u4 + d.kind * W8 + c8));
        add_u4_bf16(acc, d.src_ok ? __ldg(seat_b + d.src_raw * W8 + c8) : __ldg(ns_u4 + c8));
        add_u4_bf16(
            acc,
            d.pri_ok ? __ldg(tile_b + d.pri_raw * kTileCols8 + c8) : __ldg(np_u4 + c8)
        );
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::uint32_t fj = (d.rem_pack >> (static_cast<unsigned int>(j) * 8U)) & 0xFFU;
            if (fj != 0xFFU) {
                add_u4_bf16(acc, __ldg(tile_b + static_cast<int>(fj) * kTileCols8 + W8 + c8));
            }
        }
#pragma unroll
        for (int s = 0; s < 14; ++s) {
            if ((d.scal_mask & (1U << static_cast<unsigned int>(s))) != 0U) {
                add_u4_bf16(acc, __ldg(scal_u4 + s * W8 + c8));
            }
        }

        const std::size_t out_idx = r * W8 + static_cast<std::size_t>(c8);
        if (dpre_u4 != nullptr) {
            dpre_u4[out_idx] = pack_f8_bf16(acc);
        }
        const F8 hid{
            gelu_for<__nv_bfloat16>(acc.v0),
            gelu_for<__nv_bfloat16>(acc.v1),
            gelu_for<__nv_bfloat16>(acc.v2),
            gelu_for<__nv_bfloat16>(acc.v3),
            gelu_for<__nv_bfloat16>(acc.v4),
            gelu_for<__nv_bfloat16>(acc.v5),
            gelu_for<__nv_bfloat16>(acc.v6),
            gelu_for<__nv_bfloat16>(acc.v7)
        };
        dhid_u4[out_idx] = pack_f8_bf16(hid);

        if constexpr (kIsEdit) {
            F8 ed{};
            if (d.rem_pack != 0xFFFFFFFFU) {
                const uint4 wc_raw = __ldg(reinterpret_cast<const uint4*>(a.w_count) + c8);
                const uint4 wr_raw = __ldg(reinterpret_cast<const uint4*>(a.w_red) + c8);
                const uint4 be_raw = __ldg(reinterpret_cast<const uint4*>(a.b_edit) + c8);
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    EditFace ef{};
                    if (!next_unique_edit_face(d, i, s_own_cnt, s_own_red, ef)) {
                        continue;
                    }
                    const uint4 tv = __ldg(tile_b + ef.f * kTileCols8 + 2 * W8 + c8);
                    accum_edit_bf16x2(tv.x, be_raw.x, wc_raw.x, wr_raw.x, ef, ed.v0, ed.v1);
                    accum_edit_bf16x2(tv.y, be_raw.y, wc_raw.y, wr_raw.y, ef, ed.v2, ed.v3);
                    accum_edit_bf16x2(tv.z, be_raw.z, wc_raw.z, wr_raw.z, ef, ed.v4, ed.v5);
                    accum_edit_bf16x2(tv.w, be_raw.w, wc_raw.w, wr_raw.w, ef, ed.v6, ed.v7);
                }
            }
            dlta_u4[out_idx] = pack_f8_bf16(ed);
        }
    }
}

template <typename T, bool kIsEdit>
__global__ void __launch_bounds__(256) fused_desc_edit_fwd_kernel(DescFwdArgs<T> a) {
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 256 + tid;
    const int width = a.width;
    const auto w_u = static_cast<std::size_t>(width);
    const int lc = static_cast<int>(a.legal_count[b]);
    if (lc <= 0) {
        return;
    }
    const std::uint32_t row_off = a.offsets[b];

    if (a.actor_weight != nullptr && a.actor_weight[b] <= 0.0f) {
        if (col < width) {
            const T z = from_f32<T>(0.0f);
            for (int k = 0; k < lc; ++k) {
                const std::size_t out_idx =
                    (static_cast<std::size_t>(row_off) + static_cast<std::size_t>(k)) * w_u +
                    static_cast<std::size_t>(col);
                if (a.desc_pre_out != nullptr) {
                    a.desc_pre_out[out_idx] = z;
                }
                a.desc_hidden_out[out_idx] = z;
                if constexpr (kIsEdit) {
                    a.delta_hidden_out[out_idx] = z;
                }
            }
        }
        return;
    }

    __shared__ float s_own_cnt[kIsEdit ? kTileFaces : 1];
    __shared__ float s_own_red[kIsEdit ? kTileFaces : 1];
    if constexpr (kIsEdit) {
        load_own_tile_stats(a.tokens, b, tid, s_own_cnt, s_own_red);
    }
    if (col >= width) {
        return;
    }

    const float g_val =
        to_f32(a.global_term[static_cast<std::size_t>(b) * w_u + static_cast<std::size_t>(col)]);
    const float ns_val = to_f32(a.null_seat_proj[col]);
    const float np_val = to_f32(a.null_prim[col]);
    const float wc_val = kIsEdit ? to_f32(a.w_count[col]) : 0.0f;
    const float wr_val = kIsEdit ? to_f32(a.w_red[col]) : 0.0f;
    const float be_val = kIsEdit ? to_f32(a.b_edit[col]) : 0.0f;

    const int tile_cols = kIsEdit ? (3 * width) : (2 * width);
    const T* tile_b = a.tile_all +
        static_cast<std::size_t>(b) * static_cast<std::size_t>(kTileFaces) *
            static_cast<std::size_t>(tile_cols);
    const T* seat_b =
        a.seat_proj + static_cast<std::size_t>(b) * static_cast<std::size_t>(kSeatTokens) * w_u;

    const auto* desc_v = reinterpret_cast<const uint4*>(a.desc_i8);
    for (int k = 0; k < lc; ++k) {
        const std::size_t r = static_cast<std::size_t>(row_off) + static_cast<std::size_t>(k);
        const DecodedDesc d = decode_desc_i8(desc_v[r]);

        float acc = g_val + to_f32(a.kind_table[d.kind * width + col]);
        acc += d.src_ok ? to_f32(seat_b[d.src_raw * width + col]) : ns_val;
        acc += d.pri_ok ? to_f32(tile_b[d.pri_raw * tile_cols + col]) : np_val;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::uint32_t fj = (d.rem_pack >> (static_cast<unsigned int>(j) * 8U)) & 0xFFU;
            if (fj != 0xFFU) {
                acc += to_f32(tile_b[static_cast<int>(fj) * tile_cols + width + col]);
            }
        }
#pragma unroll
        for (int s = 0; s < 14; ++s) {
            if ((d.scal_mask & (1U << static_cast<unsigned int>(s))) != 0U) {
                acc += to_f32(a.w_scal_t[s * width + col]);
            }
        }

        const std::size_t out_idx = r * w_u + static_cast<std::size_t>(col);
        if (a.desc_pre_out != nullptr) {
            a.desc_pre_out[out_idx] = from_f32<T>(acc);
        }
        a.desc_hidden_out[out_idx] = from_f32<T>(gelu_for<T>(acc));

        if constexpr (kIsEdit) {
            float d_edit = 0.0f;
#pragma unroll 1
            for (int i = 0; i < 4; ++i) {
                EditFace ef{};
                if (!next_unique_edit_face(d, i, s_own_cnt, s_own_red, ef)) {
                    continue;
                }
                const float base = to_f32(tile_b[ef.f * tile_cols + 2 * width + col]) + be_val;
                d_edit += gelu_for<T>(base + ef.ac * wc_val + ef.ar * wr_val) -
                    gelu_for<T>(base + ef.bc * wc_val + ef.br * wr_val);
            }
            a.delta_hidden_out[out_idx] = from_f32<T>(d_edit);
        }
    }
}

}  // namespace

namespace detail {

void launch_fused_desc_edit_fwd_bf16_masked(
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const __nv_bfloat16* tokens_bf16,
    const __nv_bfloat16* kind_table,
    const __nv_bfloat16* seat_proj,
    const __nv_bfloat16* null_seat_proj,
    const __nv_bfloat16* tile_all,
    const __nv_bfloat16* null_prim,
    const __nv_bfloat16* global_term,
    const __nv_bfloat16* w_scal_t,
    const __nv_bfloat16* w_count,
    const __nv_bfloat16* w_red,
    const __nv_bfloat16* b_edit,
    __nv_bfloat16* desc_pre_out,
    __nv_bfloat16* desc_hidden_out,
    __nv_bfloat16* delta_hidden_out,
    bool is_edit,
    int batch,
    int width,
    cudaStream_t stream,
    std::uint8_t* desc_hidden_fp8,
    const float* desc_inv_scale,
    std::uint32_t* desc_amax_cur,
    std::uint8_t* delta_hidden_fp8,
    const float* delta_inv_scale,
    std::uint32_t* delta_amax_cur,
    const float* actor_weight
) {
    if (batch <= 0) {
        return;
    }
    const bool fp8_out = (desc_hidden_fp8 != nullptr);
    const DescFwdArgs<__nv_bfloat16> args{
        desc_i8,
        offsets,
        legal_count,
        tokens_bf16,
        kind_table,
        seat_proj,
        null_seat_proj,
        tile_all,
        null_prim,
        global_term,
        w_scal_t,
        is_edit ? w_count : nullptr,
        is_edit ? w_red : nullptr,
        is_edit ? b_edit : nullptr,
        desc_pre_out,
        desc_hidden_out,
        is_edit ? delta_hidden_out : nullptr,
        width,
        actor_weight,
        fp8_out ? static_cast<void*>(desc_hidden_fp8) : static_cast<void*>(desc_hidden_out),
        is_edit ? (fp8_out ? static_cast<void*>(delta_hidden_fp8)
                           : static_cast<void*>(delta_hidden_out))
                : nullptr,
        fp8_out ? desc_inv_scale : nullptr,
        (is_edit && fp8_out) ? delta_inv_scale : nullptr,
        fp8_out ? desc_amax_cur : nullptr,
        (is_edit && fp8_out) ? delta_amax_cur : nullptr
    };
    const auto grid_b = static_cast<unsigned int>(batch);
    if (width == 128) {
        if (is_edit && fp8_out) {
            fused_desc_edit_fwd_bf16_d128_kernel<true, true><<<grid_b, 256U, 0, stream>>>(args);
        } else if (is_edit) {
            fused_desc_edit_fwd_bf16_d128_kernel<true, false><<<grid_b, 256U, 0, stream>>>(args);
        } else if (fp8_out) {
            fused_desc_edit_fwd_bf16_d128_kernel<false, true><<<grid_b, 256U, 0, stream>>>(args);
        } else {
            fused_desc_edit_fwd_bf16_d128_kernel<false, false><<<grid_b, 256U, 0, stream>>>(args);
        }
        return;
    }
    auto aligned16 = [](const void* p) noexcept {
        return p == nullptr || ((reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U);
    };
    if (width == 512 && !fp8_out && aligned16(kind_table) && aligned16(seat_proj) &&
        aligned16(null_seat_proj) && aligned16(tile_all) && aligned16(null_prim) &&
        aligned16(global_term) && aligned16(w_scal_t) && aligned16(args.w_count) &&
        aligned16(args.w_red) && aligned16(args.b_edit) && aligned16(desc_pre_out) &&
        aligned16(desc_hidden_out) && aligned16(args.delta_hidden_out)) {
        if (is_edit) {
            fused_desc_edit_fwd_bf16_w512_kernel<true><<<grid_b, 256U, 0, stream>>>(args);
        } else {
            fused_desc_edit_fwd_bf16_w512_kernel<false><<<grid_b, 256U, 0, stream>>>(args);
        }
        return;
    }
    const dim3 grid(grid_b, (static_cast<unsigned int>(width) + 255U) / 256U);
    const unsigned int threads = (width > 256) ? 256U : static_cast<unsigned int>(width);
    if (is_edit) {
        fused_desc_edit_fwd_kernel<__nv_bfloat16, true><<<grid, threads, 0, stream>>>(args);
    } else {
        fused_desc_edit_fwd_kernel<__nv_bfloat16, false><<<grid, threads, 0, stream>>>(args);
    }
}

}  // namespace detail

void launch_fused_desc_edit_fwd_bf16(
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const __nv_bfloat16* tokens_bf16,
    const __nv_bfloat16* kind_table,
    const __nv_bfloat16* seat_proj,
    const __nv_bfloat16* null_seat_proj,
    const __nv_bfloat16* tile_all,
    const __nv_bfloat16* null_prim,
    const __nv_bfloat16* global_term,
    const __nv_bfloat16* w_scal_t,
    const __nv_bfloat16* w_count,
    const __nv_bfloat16* w_red,
    const __nv_bfloat16* b_edit,
    __nv_bfloat16* desc_pre_out,
    __nv_bfloat16* desc_hidden_out,
    __nv_bfloat16* delta_hidden_out,
    bool is_edit,
    int batch,
    int width,
    cudaStream_t stream,
    std::uint8_t* desc_hidden_fp8,
    const float* desc_inv_scale,
    std::uint32_t* desc_amax_cur,
    std::uint8_t* delta_hidden_fp8,
    const float* delta_inv_scale,
    std::uint32_t* delta_amax_cur
) {
    detail::launch_fused_desc_edit_fwd_bf16_masked(
        desc_i8,
        offsets,
        legal_count,
        tokens_bf16,
        kind_table,
        seat_proj,
        null_seat_proj,
        tile_all,
        null_prim,
        global_term,
        w_scal_t,
        w_count,
        w_red,
        b_edit,
        desc_pre_out,
        desc_hidden_out,
        delta_hidden_out,
        is_edit,
        batch,
        width,
        stream,
        desc_hidden_fp8,
        desc_inv_scale,
        desc_amax_cur,
        delta_hidden_fp8,
        delta_inv_scale,
        delta_amax_cur,
        nullptr
    );
}

void launch_fused_desc_edit_fwd_fp32(
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const float* tokens_fp32,
    const float* kind_table,
    const float* seat_proj,
    const float* null_seat_proj,
    const float* tile_all,
    const float* null_prim,
    const float* global_term,
    const float* w_scal_t,
    const float* w_count,
    const float* w_red,
    const float* b_edit,
    float* desc_pre_out,
    float* desc_hidden_out,
    float* delta_hidden_out,
    bool is_edit,
    int batch,
    int width,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    const DescFwdArgs<float> args{
        desc_i8,
        offsets,
        legal_count,
        tokens_fp32,
        kind_table,
        seat_proj,
        null_seat_proj,
        tile_all,
        null_prim,
        global_term,
        w_scal_t,
        is_edit ? w_count : nullptr,
        is_edit ? w_red : nullptr,
        is_edit ? b_edit : nullptr,
        desc_pre_out,
        desc_hidden_out,
        is_edit ? delta_hidden_out : nullptr,
        width
    };
    const dim3 grid(
        static_cast<unsigned int>(batch),
        (static_cast<unsigned int>(width) + 255U) / 256U
    );
    const unsigned int threads = (width > 256) ? 256U : static_cast<unsigned int>(width);
    if (is_edit) {
        fused_desc_edit_fwd_kernel<float, true><<<grid, threads, 0, stream>>>(args);
    } else {
        fused_desc_edit_fwd_kernel<float, false><<<grid, threads, 0, stream>>>(args);
    }
}

}  // namespace hydra3::kernels
