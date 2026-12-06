#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

#include "detail/mxfp8_common.cuh"
#include "detail/scorer_common.cuh"
#include "hydra3/config.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/kernels/g4/scorer_edit_bwd_g4.cuh"

namespace hydra3::kernels {

namespace {

using detail::desc_i8_at;
using detail::dgelu_for;
using detail::from_f32;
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

template <typename T>
__device__ __forceinline__ void load_own_tile_stats_nosync(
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
}

__device__ __forceinline__ void zero_slice_u4(
    void* base,
    int slices,
    int row_u4,
    int slice_u4,
    int base_u4,
    int tid,
    int stride
) {
    auto* dst = reinterpret_cast<uint4*>(base);
    const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
    const int total = slices * slice_u4;
    for (int i = tid; i < total; i += stride) {
        const int sl = i / slice_u4;
        dst[sl * row_u4 + base_u4 + (i - sl * slice_u4)] = z4;
    }
}

template <typename T>
struct DescBwdArgs {
    const std::int8_t* desc_i8;
    const std::uint32_t* offsets;
    const std::uint8_t* legal_count;
    const T *tokens, *tile_all, *w_count, *w_red, *b_edit;
    const T *desc_pre, *d_desc_hidden, *d_delta_hidden;
    T *d_tile_all, *d_seat_proj, *d_global_term;
    PackedScorerGradsF32 shared_grads;
    int batch = 0;
    int width = 0;
    const float* actor_weight = nullptr;
    std::uint8_t* fp8_d_tile_all = nullptr;
    const float* d_dtile_inv_scale = nullptr;
    std::uint32_t* d_dtile_amax_cur = nullptr;
};

// Vectorized bf16x2 backward body supporting W=128 (64 threads, 16 KiB SMEM),
// W=256 (128 threads, 32 KiB SMEM), and W=512 (grid=(B,2), 128 threads, 32 KiB
// SMEM = 3 CTAs/SM), with PTX red.global.v2.f32.add, masked/zero-grad early
// skip, and optional fused FP8 E5M2 emission of d_tile_all while L1/L2-hot.
template <bool kIsEdit, int kWidth, int kCtaCols2>
__device__ __forceinline__ void fused_desc_edit_bwd_bf16_vec2_impl(
    const DescBwdArgs<__nv_bfloat16>& a
) {
    constexpr int W = kWidth;
    constexpr int W2 = kWidth >> 1;
    constexpr int kChans = kIsEdit ? 3 : 2;
    constexpr int kTileCols = kChans * W;
    constexpr int kTileCols2 = kChans * W2;

    const int b = static_cast<int>(blockIdx.x);
    if (b >= a.batch) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int col_base2 = static_cast<int>(blockIdx.y) * kCtaCols2;
    const int col2 = col_base2 + tid;
    const int lc = static_cast<int>(a.legal_count[b]);
    const bool masked = (lc <= 0) || (a.actor_weight != nullptr && a.actor_weight[b] <= 0.0f);

    const std::size_t tile_b_off =
        static_cast<std::size_t>(b) * static_cast<std::size_t>(kTileFaces * kTileCols);
    __nv_bfloat16* d_tile_b = a.d_tile_all + tile_b_off;
    auto* d_tile_v2 = reinterpret_cast<__nv_bfloat162*>(d_tile_b);
    auto* d_seat_v2 = reinterpret_cast<__nv_bfloat162*>(
        a.d_seat_proj + static_cast<std::size_t>(b) * static_cast<std::size_t>(kSeatTokens * W)
    );
    auto* d_glob_v2 =
        reinterpret_cast<__nv_bfloat162*>(a.d_global_term + static_cast<std::size_t>(b) * W);

    if (masked) {
        if (a.fp8_d_tile_all != nullptr) {
            zero_slice_u4(
                a.fp8_d_tile_all + tile_b_off,
                kTileFaces * kChans,
                kWidth >> 4,
                kCtaCols2 >> 3,
                col_base2 >> 3,
                tid,
                kCtaCols2
            );
        } else {
            zero_slice_u4(
                d_tile_b,
                kTileFaces * kChans,
                kWidth >> 3,
                kCtaCols2 >> 2,
                col_base2 >> 2,
                tid,
                kCtaCols2
            );
        }
        const __nv_bfloat162 z2 = __floats2bfloat162_rn(0.0f, 0.0f);
#pragma unroll
        for (int s = 0; s < kSeatTokens; ++s) {
            d_seat_v2[s * W2 + col2] = z2;
        }
        d_glob_v2[col2] = z2;
        return;
    }

    zero_slice_u4(
        d_tile_b,
        kTileFaces * kChans,
        kWidth >> 3,
        kCtaCols2 >> 2,
        col_base2 >> 2,
        tid,
        kCtaCols2
    );

    __shared__ float s_own_cnt[kIsEdit ? kTileFaces : 1];
    __shared__ float s_own_red[kIsEdit ? kTileFaces : 1];
    __shared__ float2 s_shg[32][kCtaCols2];
    if constexpr (kIsEdit) {
        load_own_tile_stats_nosync(a.tokens, b, tid, s_own_cnt, s_own_red);
    }
    const float2 zf2 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int s = 0; s < 32; ++s) {
        s_shg[s][tid] = zf2;
    }
    __syncthreads();

    auto ld2 = [](const __nv_bfloat162* p) -> float2 {
        return __bfloat1622float2(*p);
    };
    auto add_tile2 = [&](int idx2, float g0, float g1) {
        const float2 cur = ld2(d_tile_v2 + idx2);
        d_tile_v2[idx2] = __floats2bfloat162_rn(cur.x + g0, cur.y + g1);
    };
    auto add_sh2 = [&](int slot, float g0, float g1) {
        float2 v = s_shg[slot][tid];
        v.x += g0;
        v.y += g1;
        s_shg[slot][tid] = v;
    };

    const float2 wc_v =
        kIsEdit ? ld2(reinterpret_cast<const __nv_bfloat162*>(a.w_count) + col2) : zf2;
    const float2 wr_v =
        kIsEdit ? ld2(reinterpret_cast<const __nv_bfloat162*>(a.w_red) + col2) : zf2;
    const float2 be_v =
        kIsEdit ? ld2(reinterpret_cast<const __nv_bfloat162*>(a.b_edit) + col2) : zf2;

    const auto* tile_v2 = reinterpret_cast<const __nv_bfloat162*>(a.tile_all + tile_b_off);
    const auto* desc_v = reinterpret_cast<const uint4*>(a.desc_i8);
    const auto* dpre_v2 = reinterpret_cast<const __nv_bfloat162*>(a.desc_pre);
    const auto* ddh_v2 = reinterpret_cast<const __nv_bfloat162*>(a.d_desc_hidden);
    const auto* ddl_v2 = reinterpret_cast<const __nv_bfloat162*>(a.d_delta_hidden);

    float ag0 = 0.0f, ag1 = 0.0f;
    float as00 = 0.0f, as01 = 0.0f, as10 = 0.0f, as11 = 0.0f;
    float as20 = 0.0f, as21 = 0.0f, as30 = 0.0f, as31 = 0.0f;
    bool shg_dirty = false;
    const std::uint32_t row_off = a.offsets[b];

    for (int k = 0; k < lc; ++k) {
        const std::size_t r = static_cast<std::size_t>(row_off) + static_cast<std::size_t>(k);
        const std::size_t r2 = r * W2 + static_cast<std::size_t>(col2);
        const float2 dy2 = ld2(ddh_v2 + r2);
        const float2 gdh = kIsEdit ? ld2(ddl_v2 + r2) : zf2;
        if (dy2.x == 0.0f && dy2.y == 0.0f && (!kIsEdit || (gdh.x == 0.0f && gdh.y == 0.0f))) {
            continue;
        }
        shg_dirty = true;
        const DecodedDesc d = decode_desc_i8(desc_v[r]);

        const float2 zp2 = ld2(dpre_v2 + r2);
        const float g0 = dy2.x * dgelu_for<__nv_bfloat16>(zp2.x);
        const float g1 = dy2.y * dgelu_for<__nv_bfloat16>(zp2.y);

        ag0 += g0;
        ag1 += g1;
        add_sh2(d.kind, g0, g1);
        if (d.src_ok) {
            as00 += (d.src_raw == 0) ? g0 : 0.0f;
            as01 += (d.src_raw == 0) ? g1 : 0.0f;
            as10 += (d.src_raw == 1) ? g0 : 0.0f;
            as11 += (d.src_raw == 1) ? g1 : 0.0f;
            as20 += (d.src_raw == 2) ? g0 : 0.0f;
            as21 += (d.src_raw == 2) ? g1 : 0.0f;
            as30 += (d.src_raw == 3) ? g0 : 0.0f;
            as31 += (d.src_raw == 3) ? g1 : 0.0f;
        } else {
            add_sh2(13, g0, g1);
        }
        if (d.pri_ok) {
            add_tile2(d.pri_raw * kTileCols2 + col2, g0, g1);
        } else {
            add_sh2(14, g0, g1);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::uint32_t fj = (d.rem_pack >> (static_cast<unsigned int>(j) * 8U)) & 0xFFU;
            if (fj != 0xFFU) {
                add_tile2(static_cast<int>(fj) * kTileCols2 + W2 + col2, g0, g1);
            }
        }
#pragma unroll
        for (int s = 0; s < 14; ++s) {
            if ((d.scal_mask & (1U << static_cast<unsigned int>(s))) != 0U) {
                add_sh2(15 + s, g0, g1);
            }
        }

        if constexpr (kIsEdit) {
#pragma unroll 1
            for (int i = 0; i < 4; ++i) {
                EditFace ef{};
                if (!next_unique_edit_face(d, i, s_own_cnt, s_own_red, ef)) {
                    continue;
                }
                const int tidx2 = ef.f * kTileCols2 + 2 * W2 + col2;
                const float2 tv = ld2(tile_v2 + tidx2);
                const float b0 = tv.x + be_v.x;
                const float b1 = tv.y + be_v.y;
                const float ga0 =
                    gdh.x * dgelu_for<__nv_bfloat16>(b0 + ef.ac * wc_v.x + ef.ar * wr_v.x);
                const float gb0 =
                    -gdh.x * dgelu_for<__nv_bfloat16>(b0 + ef.bc * wc_v.x + ef.br * wr_v.x);
                const float ga1 =
                    gdh.y * dgelu_for<__nv_bfloat16>(b1 + ef.ac * wc_v.y + ef.ar * wr_v.y);
                const float gb1 =
                    -gdh.y * dgelu_for<__nv_bfloat16>(b1 + ef.bc * wc_v.y + ef.br * wr_v.y);
                const float gbase0 = ga0 + gb0;
                const float gbase1 = ga1 + gb1;
                add_tile2(tidx2, gbase0, gbase1);
                add_sh2(29, ga0 * ef.ac + gb0 * ef.bc, ga1 * ef.ac + gb1 * ef.bc);
                add_sh2(30, ga0 * ef.ar + gb0 * ef.br, ga1 * ef.ar + gb1 * ef.br);
                add_sh2(31, gbase0, gbase1);
            }
        }
    }

    d_seat_v2[0 * W2 + col2] = __floats2bfloat162_rn(as00, as01);
    d_seat_v2[1 * W2 + col2] = __floats2bfloat162_rn(as10, as11);
    d_seat_v2[2 * W2 + col2] = __floats2bfloat162_rn(as20, as21);
    d_seat_v2[3 * W2 + col2] = __floats2bfloat162_rn(as30, as31);
    d_glob_v2[col2] = __floats2bfloat162_rn(ag0, ag1);

    if (a.fp8_d_tile_all != nullptr) {
        const float inv_sc = *a.d_dtile_inv_scale;
        auto* fp8_tile_v2 = reinterpret_cast<std::uint16_t*>(a.fp8_d_tile_all + tile_b_off);
        float lmax = 0.0f;
        for (int f = 0; f < kTileFaces; ++f) {
            const int row_base2 = f * kTileCols2 + col2;
#pragma unroll
            for (int ch = 0; ch < kChans; ++ch) {
                const int idx2 = row_base2 + ch * W2;
                if (shg_dirty) {
                    const float2 v = ld2(d_tile_v2 + idx2);
                    lmax = fmaxf(lmax, fmaxf(fabsf(v.x), fabsf(v.y)));
                    const __nv_fp8x2_e5m2 q(make_float2(v.x * inv_sc, v.y * inv_sc));
                    fp8_tile_v2[idx2] = q.__x;
                } else {
                    fp8_tile_v2[idx2] = 0U;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFU, lmax, off));
        }
        if ((tid & 31) == 0 && a.d_dtile_amax_cur != nullptr && isfinite(lmax)) {
            const std::uint32_t u = __float_as_uint(lmax);
            if (u > *a.d_dtile_amax_cur) {
                atomicMax(a.d_dtile_amax_cur, u);
            }
        }
    }

    if (!shg_dirty) {
        return;
    }

    auto flush2 = [&](int slot, float* dst_base) {
        const float2 v = s_shg[slot][tid];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        if (v.x != 0.0f || v.y != 0.0f) {
            asm volatile("red.global.v2.f32.add [%0], {%1, %2};\n"
                         :
                         : "l"(dst_base + 2 * col2), "f"(v.x), "f"(v.y)
                         : "memory");
        }
#else
        if (v.x != 0.0f) {
            atomicAdd(dst_base + 2 * col2 + 0, v.x);
        }
        if (v.y != 0.0f) {
            atomicAdd(dst_base + 2 * col2 + 1, v.y);
        }
#endif
    };
    for (int k = 0; k < kActionKindCount; ++k) {
        flush2(k, a.shared_grads.d_kind_table + k * W);
    }
    flush2(13, a.shared_grads.d_null_seat_proj);
    flush2(14, a.shared_grads.d_null_prim);
    for (int s = 0; s < 14; ++s) {
        flush2(15 + s, a.shared_grads.d_w_scal_t + s * W);
    }
    if constexpr (kIsEdit) {
        flush2(29, a.shared_grads.d_w_count);
        flush2(30, a.shared_grads.d_w_red);
        flush2(31, a.shared_grads.d_b_edit);
    }
}

template <bool kIsEdit>
__global__ void __launch_bounds__(64) fused_desc_edit_bwd_bf16_d128_kernel(
    DescBwdArgs<__nv_bfloat16> a
) {
    fused_desc_edit_bwd_bf16_vec2_impl<kIsEdit, 128, 64>(a);
}

template <bool kIsEdit>
__global__ void __launch_bounds__(128) fused_desc_edit_bwd_bf16_w256_kernel(
    DescBwdArgs<__nv_bfloat16> a
) {
    fused_desc_edit_bwd_bf16_vec2_impl<kIsEdit, 256, 128>(a);
}

template <bool kIsEdit>
__global__ void __launch_bounds__(128) fused_desc_edit_bwd_bf16_w512_kernel(
    DescBwdArgs<__nv_bfloat16> a
) {
    fused_desc_edit_bwd_bf16_vec2_impl<kIsEdit, 512, 128>(a);
}

// Generic fallback backward kernel (FP32 or arbitrary widths).
template <typename T, bool kIsEdit>
__global__ void __launch_bounds__(256) fused_desc_edit_bwd_kernel(DescBwdArgs<T> a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int width = a.width;
    const auto w_u = static_cast<std::size_t>(width);
    const int col = static_cast<int>(blockIdx.y) * 256 + tid;
    const int tile_cols = kIsEdit ? (3 * width) : (2 * width);
    const auto tc_u = static_cast<std::size_t>(tile_cols);
    const T zero_t = from_f32<T>(0.0f);

    __shared__ float s_own_cnt[kTileFaces];
    __shared__ float s_own_red[kTileFaces];
    __shared__ float s_shg[32][128];

    const bool use_smem_acc = (width <= 128);
    if (use_smem_acc) {
#pragma unroll
        for (int s = 0; s < 32; ++s) {
            s_shg[s][tid] = 0.0f;
        }
    }

    const float wc_val = (kIsEdit && col < width) ? to_f32(a.w_count[col]) : 0.0f;
    const float wr_val = (kIsEdit && col < width) ? to_f32(a.w_red[col]) : 0.0f;
    const float be_val = (kIsEdit && col < width) ? to_f32(a.b_edit[col]) : 0.0f;
    const auto* desc_v = reinterpret_cast<const uint4*>(a.desc_i8);

    auto add_shared = [&](int slot, float* direct_ptr, float val) {
        if (use_smem_acc) {
            s_shg[slot][tid] += val;
        } else {
            atomicAdd(direct_ptr, val);
        }
    };

    for (int b = static_cast<int>(blockIdx.x); b < a.batch; b += static_cast<int>(gridDim.x)) {
        const auto b_u = static_cast<std::size_t>(b);
        const std::size_t tile_off = b_u * static_cast<std::size_t>(kTileFaces) * tc_u;
        T* d_tile_b = a.d_tile_all + tile_off;

        const int lc = static_cast<int>(a.legal_count[b]);
        const bool masked = (lc <= 0) || (a.actor_weight != nullptr && a.actor_weight[b] <= 0.0f);
        bool need_sync = false;
        bool vec_zeroed = false;
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            if (gridDim.y == 1U && (width & 7) == 0) {
                const int total_u4 = (kTileFaces * tile_cols) >> 3;
                auto* dt_u4 = reinterpret_cast<uint4*>(d_tile_b);
                const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
                for (int i = tid; i < total_u4; i += width) {
                    dt_u4[i] = z4;
                }
                need_sync = !masked;
                vec_zeroed = true;
            }
        }
        if (!vec_zeroed && col < width) {
            for (int f = 0; f < kTileFaces; ++f) {
                d_tile_b[f * tile_cols + col] = zero_t;
                d_tile_b[f * tile_cols + width + col] = zero_t;
                if constexpr (kIsEdit) {
                    d_tile_b[f * tile_cols + 2 * width + col] = zero_t;
                }
            }
        }

        if (masked) {
            if (col < width) {
                T* d_seat_b = a.d_seat_proj + b_u * static_cast<std::size_t>(kSeatTokens) * w_u;
                for (int s = 0; s < kSeatTokens; ++s) {
                    d_seat_b[s * width + col] = zero_t;
                }
                a.d_global_term[b_u * w_u + static_cast<std::size_t>(col)] = zero_t;
            }
            continue;
        }

        if constexpr (kIsEdit) {
            load_own_tile_stats_nosync(a.tokens, b, tid, s_own_cnt, s_own_red);
            need_sync = true;
        }
        if (need_sync) {
            __syncthreads();
        }

        if (col < width) {
            const T* tile_b = a.tile_all + tile_off;
            float acc_glob = 0.0f;
            float acc_seat0 = 0.0f, acc_seat1 = 0.0f, acc_seat2 = 0.0f, acc_seat3 = 0.0f;
            const std::uint32_t row_off = a.offsets[b];

            for (int k = 0; k < lc; ++k) {
                const std::size_t r =
                    static_cast<std::size_t>(row_off) + static_cast<std::size_t>(k);
                const DecodedDesc d = decode_desc_i8(desc_v[r]);

                const std::size_t r_idx = r * w_u + static_cast<std::size_t>(col);
                const float g_acc =
                    to_f32(a.d_desc_hidden[r_idx]) * dgelu_for<T>(to_f32(a.desc_pre[r_idx]));
                acc_glob += g_acc;
                add_shared(d.kind, a.shared_grads.d_kind_table + d.kind * width + col, g_acc);
                if (d.src_ok) {
                    acc_seat0 += (d.src_raw == 0) ? g_acc : 0.0f;
                    acc_seat1 += (d.src_raw == 1) ? g_acc : 0.0f;
                    acc_seat2 += (d.src_raw == 2) ? g_acc : 0.0f;
                    acc_seat3 += (d.src_raw == 3) ? g_acc : 0.0f;
                } else {
                    add_shared(13, a.shared_grads.d_null_seat_proj + col, g_acc);
                }
                if (d.pri_ok) {
                    const int tidx = d.pri_raw * tile_cols + col;
                    d_tile_b[tidx] = from_f32<T>(to_f32(d_tile_b[tidx]) + g_acc);
                } else {
                    add_shared(14, a.shared_grads.d_null_prim + col, g_acc);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const std::uint32_t fj =
                        (d.rem_pack >> (static_cast<unsigned int>(j) * 8U)) & 0xFFU;
                    if (fj != 0xFFU) {
                        const int tidx = static_cast<int>(fj) * tile_cols + width + col;
                        d_tile_b[tidx] = from_f32<T>(to_f32(d_tile_b[tidx]) + g_acc);
                    }
                }
#pragma unroll 1
                for (int s = 0; s < 14; ++s) {
                    if ((d.scal_mask & (1U << static_cast<unsigned int>(s))) != 0U) {
                        add_shared(15 + s, a.shared_grads.d_w_scal_t + s * width + col, g_acc);
                    }
                }

                if constexpr (kIsEdit) {
                    const float g_dh = to_f32(a.d_delta_hidden[r_idx]);
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        EditFace ef{};
                        if (!next_unique_edit_face(d, i, s_own_cnt, s_own_red, ef)) {
                            continue;
                        }
                        const float base =
                            to_f32(tile_b[ef.f * tile_cols + 2 * width + col]) + be_val;
                        const float ga =
                            g_dh * dgelu_for<T>(base + ef.ac * wc_val + ef.ar * wr_val);
                        const float gb =
                            -g_dh * dgelu_for<T>(base + ef.bc * wc_val + ef.br * wr_val);
                        const float g_base = ga + gb;
                        const int tidx = ef.f * tile_cols + 2 * width + col;
                        d_tile_b[tidx] = from_f32<T>(to_f32(d_tile_b[tidx]) + g_base);
                        add_shared(29, a.shared_grads.d_w_count + col, ga * ef.ac + gb * ef.bc);
                        add_shared(30, a.shared_grads.d_w_red + col, ga * ef.ar + gb * ef.br);
                        add_shared(31, a.shared_grads.d_b_edit + col, g_base);
                    }
                }
            }

            T* d_seat_b = a.d_seat_proj + b_u * static_cast<std::size_t>(kSeatTokens) * w_u;
            d_seat_b[0 * width + col] = from_f32<T>(acc_seat0);
            d_seat_b[1 * width + col] = from_f32<T>(acc_seat1);
            d_seat_b[2 * width + col] = from_f32<T>(acc_seat2);
            d_seat_b[3 * width + col] = from_f32<T>(acc_seat3);
            a.d_global_term[b_u * w_u + static_cast<std::size_t>(col)] = from_f32<T>(acc_glob);
        }
        if constexpr (kIsEdit) {
            __syncthreads();
        }
    }

    if (use_smem_acc && col < width) {
        auto flush1 = [&](int slot, float* dst) {
            if (s_shg[slot][tid] != 0.0f) {
                atomicAdd(dst, s_shg[slot][tid]);
            }
        };
        for (int k = 0; k < kActionKindCount; ++k) {
            flush1(k, a.shared_grads.d_kind_table + k * width + col);
        }
        flush1(13, a.shared_grads.d_null_seat_proj + col);
        flush1(14, a.shared_grads.d_null_prim + col);
        for (int s = 0; s < 14; ++s) {
            flush1(15 + s, a.shared_grads.d_w_scal_t + s * width + col);
        }
        if constexpr (kIsEdit) {
            flush1(29, a.shared_grads.d_w_count + col);
            flush1(30, a.shared_grads.d_w_red + col);
            flush1(31, a.shared_grads.d_b_edit + col);
        }
    }
}

}  // namespace

namespace detail {

bool launch_fused_desc_edit_bwd_bf16_ext(
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const __nv_bfloat16* tokens_bf16,
    const __nv_bfloat16* tile_all,
    const __nv_bfloat16* w_count,
    const __nv_bfloat16* w_red,
    const __nv_bfloat16* b_edit,
    const __nv_bfloat16* desc_pre,
    const __nv_bfloat16* d_desc_hidden,
    const __nv_bfloat16* d_delta_hidden,
    __nv_bfloat16* d_tile_all,
    __nv_bfloat16* d_seat_proj,
    __nv_bfloat16* d_global_term,
    const PackedScorerGradsF32& shared_grads,
    bool is_edit,
    int batch,
    int width,
    cudaStream_t stream,
    const float* actor_weight,
    std::uint8_t* fp8_d_tile_all,
    const float* d_dtile_inv_scale,
    std::uint32_t* d_dtile_amax_cur
) {
    const bool want_fp8 = (fp8_d_tile_all != nullptr && d_dtile_inv_scale != nullptr);
    if (batch <= 0) {
        return want_fp8;
    }
    auto aligned = [](const void* p, std::uintptr_t mask) noexcept {
        return p == nullptr || ((reinterpret_cast<std::uintptr_t>(p) & mask) == 0U);
    };
    const DescBwdArgs<__nv_bfloat16> args{
        desc_i8,
        offsets,
        legal_count,
        tokens_bf16,
        tile_all,
        is_edit ? w_count : nullptr,
        is_edit ? w_red : nullptr,
        is_edit ? b_edit : nullptr,
        desc_pre,
        d_desc_hidden,
        is_edit ? d_delta_hidden : nullptr,
        d_tile_all,
        d_seat_proj,
        d_global_term,
        shared_grads,
        batch,
        width,
        actor_weight,
        want_fp8 ? fp8_d_tile_all : nullptr,
        want_fp8 ? d_dtile_inv_scale : nullptr,
        want_fp8 ? d_dtile_amax_cur : nullptr
    };
    const bool vec2_ok = (width == 128 || width == 256 || width == 512) &&
        aligned(d_tile_all, 15U) && aligned(args.fp8_d_tile_all, 15U) && aligned(tile_all, 3U) &&
        aligned(d_seat_proj, 3U) && aligned(d_global_term, 3U) && aligned(desc_pre, 3U) &&
        aligned(d_desc_hidden, 3U) && aligned(args.d_delta_hidden, 3U) &&
        aligned(args.w_count, 3U) && aligned(args.w_red, 3U) && aligned(args.b_edit, 3U);
    const auto grid_b = static_cast<unsigned int>(batch);
    if (vec2_ok) {
        static std::once_flag once;
        if (!detail::stream_is_capturing(stream)) {
            std::call_once(once, []() {
                for (const void* fn : {
                         reinterpret_cast<const void*>(fused_desc_edit_bwd_bf16_d128_kernel<true>),
                         reinterpret_cast<const void*>(fused_desc_edit_bwd_bf16_d128_kernel<false>),
                         reinterpret_cast<const void*>(fused_desc_edit_bwd_bf16_w256_kernel<true>),
                         reinterpret_cast<const void*>(fused_desc_edit_bwd_bf16_w256_kernel<false>),
                         reinterpret_cast<const void*>(fused_desc_edit_bwd_bf16_w512_kernel<true>),
                         reinterpret_cast<const void*>(fused_desc_edit_bwd_bf16_w512_kernel<false>),
                     }) {
                    detail::set_smem_carveout_100(fn);
                }
            });
        }
        if (width == 128) {
            if (is_edit) {
                fused_desc_edit_bwd_bf16_d128_kernel<true><<<grid_b, 64U, 0, stream>>>(args);
            } else {
                fused_desc_edit_bwd_bf16_d128_kernel<false><<<grid_b, 64U, 0, stream>>>(args);
            }
        } else if (width == 256) {
            if (is_edit) {
                fused_desc_edit_bwd_bf16_w256_kernel<true><<<grid_b, 128U, 0, stream>>>(args);
            } else {
                fused_desc_edit_bwd_bf16_w256_kernel<false><<<grid_b, 128U, 0, stream>>>(args);
            }
        } else {
            if (query_device_profile().is_g4) {
                const ScorerEditBwdG4Params g4_p{
                    desc_i8,
                    offsets,
                    legal_count,
                    tokens_bf16,
                    tile_all,
                    args.w_count,
                    args.w_red,
                    args.b_edit,
                    desc_pre,
                    d_desc_hidden,
                    args.d_delta_hidden,
                    d_tile_all,
                    d_seat_proj,
                    d_global_term,
                    shared_grads,
                    actor_weight,
                    args.fp8_d_tile_all,
                    args.d_dtile_inv_scale,
                    args.d_dtile_amax_cur,
                    batch,
                    is_edit,
                    want_fp8
                };
                if (launch_fused_desc_edit_bwd_bf16_w512_g4(g4_p, stream)) {
                    return want_fp8;
                }
            }
            const dim3 grid512(grid_b, 2U);
            if (is_edit) {
                fused_desc_edit_bwd_bf16_w512_kernel<true><<<grid512, 128U, 0, stream>>>(args);
            } else {
                fused_desc_edit_bwd_bf16_w512_kernel<false><<<grid512, 128U, 0, stream>>>(args);
            }
        }
        return want_fp8;
    }
    const dim3 grid(grid_b, (static_cast<unsigned int>(width) + 255U) / 256U);
    const unsigned int threads = (width > 256) ? 256U : static_cast<unsigned int>(width);
    if (is_edit) {
        fused_desc_edit_bwd_kernel<__nv_bfloat16, true><<<grid, threads, 0, stream>>>(args);
    } else {
        fused_desc_edit_bwd_kernel<__nv_bfloat16, false><<<grid, threads, 0, stream>>>(args);
    }
    return false;
}

}  // namespace detail

void launch_fused_desc_edit_bwd_bf16(
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const __nv_bfloat16* tokens_bf16,
    const __nv_bfloat16* tile_all,
    const __nv_bfloat16* w_count,
    const __nv_bfloat16* w_red,
    const __nv_bfloat16* b_edit,
    const __nv_bfloat16* desc_pre,
    const __nv_bfloat16* d_desc_hidden,
    const __nv_bfloat16* d_delta_hidden,
    __nv_bfloat16* d_tile_all,
    __nv_bfloat16* d_seat_proj,
    __nv_bfloat16* d_global_term,
    const PackedScorerGradsF32& shared_grads,
    bool is_edit,
    int batch,
    int width,
    cudaStream_t stream
) {
    (void)detail::launch_fused_desc_edit_bwd_bf16_ext(
        desc_i8,
        offsets,
        legal_count,
        tokens_bf16,
        tile_all,
        w_count,
        w_red,
        b_edit,
        desc_pre,
        d_desc_hidden,
        d_delta_hidden,
        d_tile_all,
        d_seat_proj,
        d_global_term,
        shared_grads,
        is_edit,
        batch,
        width,
        stream,
        nullptr,
        nullptr,
        nullptr,
        nullptr
    );
}

void launch_fused_desc_edit_bwd_fp32(
    const std::int8_t* desc_i8,
    const std::uint32_t* offsets,
    const std::uint8_t* legal_count,
    const float* tokens_fp32,
    const float* tile_all,
    const float* w_count,
    const float* w_red,
    const float* b_edit,
    const float* desc_pre,
    const float* d_desc_hidden,
    const float* d_delta_hidden,
    float* d_tile_all,
    float* d_seat_proj,
    float* d_global_term,
    const PackedScorerGradsF32& shared_grads,
    bool is_edit,
    int batch,
    int width,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    const DescBwdArgs<float> args{
        desc_i8,
        offsets,
        legal_count,
        tokens_fp32,
        tile_all,
        is_edit ? w_count : nullptr,
        is_edit ? w_red : nullptr,
        is_edit ? b_edit : nullptr,
        desc_pre,
        d_desc_hidden,
        is_edit ? d_delta_hidden : nullptr,
        d_tile_all,
        d_seat_proj,
        d_global_term,
        shared_grads,
        batch,
        width
    };
    const dim3 grid(
        static_cast<unsigned int>(batch),
        (static_cast<unsigned int>(width) + 255U) / 256U
    );
    const unsigned int threads = (width > 256) ? 256U : static_cast<unsigned int>(width);
    if (is_edit) {
        fused_desc_edit_bwd_kernel<float, true><<<grid, threads, 0, stream>>>(args);
    } else {
        fused_desc_edit_bwd_kernel<float, false><<<grid, threads, 0, stream>>>(args);
    }
}

}  // namespace hydra3::kernels
