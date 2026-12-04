#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/scorer_common.cuh"
#include "hydra3/config.hpp"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

using detail::desc_i8_at;
using detail::from_f32;
using detail::gelu_for;
using detail::to_f32;

// Fused forward pass for the ragged descriptor and the sparse, unique-first
// private edit. One CTA handles decision b, with grid = (B,) and block = (D,).
// It matches the algebra of model_descriptor.py and model_scorer.py:
// - An absent primary uses null_prim, and an absent source uses null_seat_proj.
// - An absent removal slot contributes 0.0f. It never uses null_tile.
// - Duplicate removal faces merge into one unique before/after state pair.
// - edit[2] is factored outside the GELU difference between before and after.
// Fast BF16 D=128 specialization: 256 threads = 4 candidate groups of 64 threads,
// each thread handling 2 BF16 columns via 4-byte vectorized loads/stores so up to
// 4 legal actions per decision execute in parallel with zero intra-loop barriers.
// When kFp8Out is true, emits E4M3 desc_hidden and delta_hidden directly.
template <bool kIsEdit, bool kFp8Out = false>
__global__ void __launch_bounds__(256) fused_desc_edit_fwd_bf16_d128_kernel(
    const std::int8_t* __restrict__ desc_i8,
    const std::uint32_t* __restrict__ offsets,
    const std::uint8_t* __restrict__ legal_count,
    const __nv_bfloat16* __restrict__ tokens,
    const __nv_bfloat16* __restrict__ kind_table,
    const __nv_bfloat16* __restrict__ seat_proj,
    const __nv_bfloat16* __restrict__ null_seat_proj,
    const __nv_bfloat16* __restrict__ tile_all,
    const __nv_bfloat16* __restrict__ null_prim,
    const __nv_bfloat16* __restrict__ global_term,
    const __nv_bfloat16* __restrict__ w_scal_t,
    const __nv_bfloat16* __restrict__ w_count,
    const __nv_bfloat16* __restrict__ w_red,
    const __nv_bfloat16* __restrict__ b_edit,
    __nv_bfloat16* __restrict__ desc_pre_out,
    void* __restrict__ desc_hidden_raw,
    void* __restrict__ delta_hidden_raw,
    const float* __restrict__ desc_inv_scale,
    std::uint32_t* __restrict__ desc_amax_cur,
    const float* __restrict__ delta_inv_scale,
    std::uint32_t* __restrict__ delta_amax_cur
) {
    constexpr int W = 128;
    constexpr int W2 = 64;
    constexpr int kTileCols2 = kIsEdit ? (3 * W2) : (2 * W2);
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lc = static_cast<int>(legal_count[b]);
    if (lc <= 0) {
        return;
    }
    const std::uint32_t row_off = offsets[b];

    __shared__ float s_own_cnt[kIsEdit ? kTileFaces : 1];
    __shared__ float s_own_red[kIsEdit ? kTileFaces : 1];
    if constexpr (kIsEdit) {
        if (tid < kTileFaces) {
            const std::size_t tok_base =
                (static_cast<std::size_t>(b) * static_cast<std::size_t>(kTokenCount) +
                 static_cast<std::size_t>(tid)) *
                static_cast<std::size_t>(kTokenWidth);
            s_own_cnt[tid] = fminf(
                fmaxf(__bfloat162float(tokens[tok_base + 0U]), 0.0f),
                static_cast<float>(kMaxOwnCount)
            );
            s_own_red[tid] = fminf(fmaxf(__bfloat162float(tokens[tok_base + 1U]), 0.0f), 1.0f);
        }
        __syncthreads();
    }

    const int grp = tid >> 6;  // 0..3
    const int c2 = tid & 63;  // 0..63 (pair of columns 2*c2, 2*c2+1)
    if (grp >= lc) {
        return;
    }

    auto ld2 = [](const __nv_bfloat162* p) -> float2 {
        return __bfloat1622float2(*p);
    };
    const auto* kind_v = reinterpret_cast<const __nv_bfloat162*>(kind_table);
    const auto* ns_v = reinterpret_cast<const __nv_bfloat162*>(null_seat_proj);
    const auto* np_v = reinterpret_cast<const __nv_bfloat162*>(null_prim);
    const auto* scal_v = reinterpret_cast<const __nv_bfloat162*>(w_scal_t);
    const auto* seat_b = reinterpret_cast<const __nv_bfloat162*>(
        seat_proj + static_cast<std::size_t>(b) * static_cast<std::size_t>(kSeatTokens) * W
    );
    const auto* tile_b = reinterpret_cast<const __nv_bfloat162*>(
        tile_all +
        static_cast<std::size_t>(b) * static_cast<std::size_t>(kTileFaces) *
            static_cast<std::size_t>(kTileCols2 * 2)
    );
    const float2 g_val =
        ld2(reinterpret_cast<const __nv_bfloat162*>(global_term) +
            static_cast<std::size_t>(b) * W2 + c2);
    const float2 ns_val = ld2(ns_v + c2);
    const float2 np_val = ld2(np_v + c2);
    const float2 wc_val = kIsEdit ? ld2(reinterpret_cast<const __nv_bfloat162*>(w_count) + c2)
                                  : make_float2(0.0f, 0.0f);
    const float2 wr_val = kIsEdit ? ld2(reinterpret_cast<const __nv_bfloat162*>(w_red) + c2)
                                  : make_float2(0.0f, 0.0f);
    const float2 be_val = kIsEdit ? ld2(reinterpret_cast<const __nv_bfloat162*>(b_edit) + c2)
                                  : make_float2(0.0f, 0.0f);

    const auto* desc_v = reinterpret_cast<const uint4*>(desc_i8);
    auto* dpre_v = reinterpret_cast<__nv_bfloat162*>(desc_pre_out);
    const float d_inv_sc = kFp8Out ? *desc_inv_scale : 0.0f;
    const float e_inv_sc = (kFp8Out && kIsEdit) ? *delta_inv_scale : 0.0f;
    float lmax_desc = 0.0f;
    float lmax_delta = 0.0f;

    for (int k = grp; k < lc; k += 4) {
        const std::size_t r = static_cast<std::size_t>(row_off) + static_cast<std::size_t>(k);
        const uint4 d_raw = desc_v[r];

        int kind = desc_i8_at(d_raw, 1);
        if (kind < 0) {
            kind = 0;
        } else if (kind >= kActionKindCount) {
            kind = kActionKindCount - 1;
        }
        const int src_raw = desc_i8_at(d_raw, 2);
        const bool src_ok = (src_raw >= 0 && src_raw < kSeatTokens);
        const int pri_raw = desc_i8_at(d_raw, 3);
        const bool pri_ok = (pri_raw >= 0 && pri_raw < kTileFaces);
        const bool pri_red = pri_ok && (desc_i8_at(d_raw, 4) > 0);
        const bool drawn = (desc_i8_at(d_raw, 5) > 0);
        const bool riichi = (desc_i8_at(d_raw, 6) > 0);
        const bool claim = (desc_i8_at(d_raw, 15) > 0);

        int rem[4];
        bool rem_ok[4];
        int rem_red[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int rr = desc_i8_at(d_raw, 7 + j);
            rem_ok[j] = (rr >= 0 && rr < kTileFaces);
            rem[j] = rem_ok[j] ? rr : 0;
            rem_red[j] = (rem_ok[j] && desc_i8_at(d_raw, 11 + j) > 0) ? 1 : 0;
        }

        const float2 kv = ld2(kind_v + kind * W2 + c2);
        float a0 = g_val.x + kv.x;
        float a1 = g_val.y + kv.y;
        const float2 sv = src_ok ? ld2(seat_b + src_raw * W2 + c2) : ns_val;
        a0 += sv.x;
        a1 += sv.y;
        const float2 pv = pri_ok ? ld2(tile_b + pri_raw * kTileCols2 + c2) : np_val;
        a0 += pv.x;
        a1 += pv.y;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (rem_ok[j]) {
                const float2 rv = ld2(tile_b + rem[j] * kTileCols2 + W2 + c2);
                a0 += rv.x;
                a1 += rv.y;
            }
        }
        auto add_sc = [&](int idx) {
            const float2 s = ld2(scal_v + idx * W2 + c2);
            a0 += s.x;
            a1 += s.y;
        };
        if (pri_red)
            add_sc(0);
        if (drawn)
            add_sc(1);
        if (riichi)
            add_sc(2);
        if (claim)
            add_sc(3);
        if (src_ok)
            add_sc(4);
        if (pri_ok)
            add_sc(5);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (rem_ok[j])
                add_sc(6 + j);
            if (rem_red[j] != 0)
                add_sc(10 + j);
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
            reinterpret_cast<std::uint16_t*>(desc_hidden_raw)[out_idx] = p.__x;
        } else {
            reinterpret_cast<__nv_bfloat162*>(desc_hidden_raw)[out_idx] =
                __floats2bfloat162_rn(g0, g1);
        }

        if constexpr (kIsEdit) {
            float e0 = 0.0f;
            float e1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (!rem_ok[i]) {
                    continue;
                }
                const int f = rem[i];
                bool dup = false;
#pragma unroll
                for (int j = 0; j < i; ++j) {
                    if (rem_ok[j] && rem[j] == f) {
                        dup = true;
                        break;
                    }
                }
                if (dup) {
                    continue;
                }
                int rem_cnt = 0;
                int rem_red_sum = 0;
#pragma unroll
                for (int j = i; j < 4; ++j) {
                    if (rem_ok[j] && rem[j] == f) {
                        ++rem_cnt;
                        rem_red_sum += rem_red[j];
                    }
                }
                const float bc = s_own_cnt[f];
                const float br = s_own_red[f];
                const float ac = fminf(
                    fmaxf(bc - static_cast<float>(rem_cnt), 0.0f),
                    static_cast<float>(kMaxOwnCount)
                );
                const float ar = fminf(fmaxf(br - static_cast<float>(rem_red_sum), 0.0f), 1.0f);
                const float2 tv = ld2(tile_b + f * kTileCols2 + 2 * W2 + c2);
                const float base0 = tv.x + be_val.x;
                const float base1 = tv.y + be_val.y;
                e0 += gelu_for<__nv_bfloat16>(base0 + ac * wc_val.x + ar * wr_val.x) -
                    gelu_for<__nv_bfloat16>(base0 + bc * wc_val.x + br * wr_val.x);
                e1 += gelu_for<__nv_bfloat16>(base1 + ac * wc_val.y + ar * wr_val.y) -
                    gelu_for<__nv_bfloat16>(base1 + bc * wc_val.y + br * wr_val.y);
            }
            if constexpr (kFp8Out) {
                lmax_delta = fmaxf(lmax_delta, fmaxf(fabsf(e0), fabsf(e1)));
                const __nv_fp8x2_e4m3 p(make_float2(e0 * e_inv_sc, e1 * e_inv_sc));
                reinterpret_cast<std::uint16_t*>(delta_hidden_raw)[out_idx] = p.__x;
            } else {
                reinterpret_cast<__nv_bfloat162*>(delta_hidden_raw)[out_idx] =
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
            if (isfinite(lmax_desc)) {
                const std::uint32_t u = __float_as_uint(lmax_desc);
                if (u > *desc_amax_cur) {
                    atomicMax(desc_amax_cur, u);
                }
            }
            if constexpr (kIsEdit) {
                if (isfinite(lmax_delta)) {
                    const std::uint32_t u = __float_as_uint(lmax_delta);
                    if (u > *delta_amax_cur) {
                        atomicMax(delta_amax_cur, u);
                    }
                }
            }
        }
    }
}

template <typename T, bool kIsEdit>
__global__ void __launch_bounds__(256) fused_desc_edit_fwd_kernel(
    const std::int8_t* __restrict__ desc_i8,
    const std::uint32_t* __restrict__ offsets,
    const std::uint8_t* __restrict__ legal_count,
    const T* __restrict__ tokens,
    const T* __restrict__ kind_table,
    const T* __restrict__ seat_proj,
    const T* __restrict__ null_seat_proj,
    const T* __restrict__ tile_all,
    const T* __restrict__ null_prim,
    const T* __restrict__ global_term,
    const T* __restrict__ w_scal_t,
    const T* __restrict__ w_count,
    const T* __restrict__ w_red,
    const T* __restrict__ b_edit,
    T* __restrict__ desc_pre_out,
    T* __restrict__ desc_hidden_out,
    T* __restrict__ delta_hidden_out,
    int width
) {
    const int b = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(threadIdx.x);
    const int lc = static_cast<int>(legal_count[b]);
    if (lc <= 0) {
        return;
    }
    const std::uint32_t row_off = offsets[b];

    __shared__ float s_own_cnt[kIsEdit ? kTileFaces : 1];
    __shared__ float s_own_red[kIsEdit ? kTileFaces : 1];

    if constexpr (kIsEdit) {
        if (col < kTileFaces) {
            const std::size_t tok_base =
                (static_cast<std::size_t>(b) * static_cast<std::size_t>(kTokenCount) +
                 static_cast<std::size_t>(col)) *
                static_cast<std::size_t>(kTokenWidth);
            s_own_cnt[col] =
                fminf(fmaxf(to_f32(tokens[tok_base + 0U]), 0.0f), static_cast<float>(kMaxOwnCount));
            s_own_red[col] = fminf(fmaxf(to_f32(tokens[tok_base + 1U]), 0.0f), 1.0f);
        }
        __syncthreads();
    }

    const float g_val = to_f32(
        global_term
            [static_cast<std::size_t>(b) * static_cast<std::size_t>(width) +
             static_cast<std::size_t>(col)]
    );
    const float ns_val = to_f32(null_seat_proj[col]);
    const float np_val = to_f32(null_prim[col]);
    const float wc_val = kIsEdit ? to_f32(w_count[col]) : 0.0f;
    const float wr_val = kIsEdit ? to_f32(w_red[col]) : 0.0f;
    const float be_val = kIsEdit ? to_f32(b_edit[col]) : 0.0f;

    const int tile_cols = kIsEdit ? (3 * width) : (2 * width);
    const T* tile_b = tile_all +
        static_cast<std::size_t>(b) * static_cast<std::size_t>(kTileFaces) *
            static_cast<std::size_t>(tile_cols);
    const T* seat_b = seat_proj +
        static_cast<std::size_t>(b) * static_cast<std::size_t>(kSeatTokens) *
            static_cast<std::size_t>(width);

    const auto* desc_v = reinterpret_cast<const uint4*>(desc_i8);
    for (int k = 0; k < lc; ++k) {
        const std::size_t r = static_cast<std::size_t>(row_off) + static_cast<std::size_t>(k);
        // Broadcast all 16 descriptor bytes via one uniform 128-bit L1 load (zero barriers).
        const uint4 d_raw = desc_v[r];

        // Sanitize all descriptor fields identically to model_action.py:48-89.
        int kind = desc_i8_at(d_raw, 1);
        if (kind < 0) {
            kind = 0;
        } else if (kind >= kActionKindCount) {
            kind = kActionKindCount - 1;
        }
        const int src_raw = desc_i8_at(d_raw, 2);
        const bool src_ok = (src_raw >= 0 && src_raw < kSeatTokens);
        const int pri_raw = desc_i8_at(d_raw, 3);
        const bool pri_ok = (pri_raw >= 0 && pri_raw < kTileFaces);
        const bool pri_red = pri_ok && (desc_i8_at(d_raw, 4) > 0);
        const bool drawn = (desc_i8_at(d_raw, 5) > 0);
        const bool riichi = (desc_i8_at(d_raw, 6) > 0);
        const bool claim = (desc_i8_at(d_raw, 15) > 0);

        int rem[4];
        bool rem_ok[4];
        int rem_red[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int rr = desc_i8_at(d_raw, 7 + j);
            rem_ok[j] = (rr >= 0 && rr < kTileFaces);
            rem[j] = rem_ok[j] ? rr : 0;
            rem_red[j] = (rem_ok[j] && desc_i8_at(d_raw, 11 + j) > 0) ? 1 : 0;
        }

        // Public descriptor linear combination:
        float acc = g_val + to_f32(kind_table[kind * width + col]);
        acc += src_ok ? to_f32(seat_b[src_raw * width + col]) : ns_val;
        acc += pri_ok ? to_f32(tile_b[pri_raw * tile_cols + col]) : np_val;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (rem_ok[j]) {
                acc += to_f32(tile_b[rem[j] * tile_cols + width + col]);
            }
        }
        // 14 binary scalar bits matching model_descriptor.py:50-62:
        if (pri_red) {
            acc += to_f32(w_scal_t[0 * width + col]);
        }
        if (drawn) {
            acc += to_f32(w_scal_t[1 * width + col]);
        }
        if (riichi) {
            acc += to_f32(w_scal_t[2 * width + col]);
        }
        if (claim) {
            acc += to_f32(w_scal_t[3 * width + col]);
        }
        if (src_ok) {
            acc += to_f32(w_scal_t[4 * width + col]);
        }
        if (pri_ok) {
            acc += to_f32(w_scal_t[5 * width + col]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (rem_ok[j]) {
                acc += to_f32(w_scal_t[(6 + j) * width + col]);
            }
            if (rem_red[j] != 0) {
                acc += to_f32(w_scal_t[(10 + j) * width + col]);
            }
        }

        const std::size_t out_idx =
            r * static_cast<std::size_t>(width) + static_cast<std::size_t>(col);
        if (desc_pre_out != nullptr) {
            desc_pre_out[out_idx] = from_f32<T>(acc);
        }
        desc_hidden_out[out_idx] = from_f32<T>(gelu_for<T>(acc));

        if constexpr (kIsEdit) {
            // Sparse unique-first private hand-edit channel (model_scorer.py:77-115).
            float d_edit = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (!rem_ok[i]) {
                    continue;
                }
                const int f = rem[i];
                bool dup = false;
#pragma unroll
                for (int j = 0; j < i; ++j) {
                    if (rem_ok[j] && rem[j] == f) {
                        dup = true;
                        break;
                    }
                }
                if (dup) {
                    continue;
                }
                int rem_cnt = 0;
                int rem_red_sum = 0;
#pragma unroll
                for (int j = i; j < 4; ++j) {
                    if (rem_ok[j] && rem[j] == f) {
                        ++rem_cnt;
                        rem_red_sum += rem_red[j];
                    }
                }
                const float bc = s_own_cnt[f];
                const float br = s_own_red[f];
                const float ac = fminf(
                    fmaxf(bc - static_cast<float>(rem_cnt), 0.0f),
                    static_cast<float>(kMaxOwnCount)
                );
                const float ar = fminf(fmaxf(br - static_cast<float>(rem_red_sum), 0.0f), 1.0f);
                const float base = to_f32(tile_b[f * tile_cols + 2 * width + col]) + be_val;
                const float after_pre = base + ac * wc_val + ar * wr_val;
                const float before_pre = base + bc * wc_val + br * wr_val;
                d_edit += gelu_for<T>(after_pre) - gelu_for<T>(before_pre);
            }
            delta_hidden_out[out_idx] = from_f32<T>(d_edit);
        }
    }
}

}  // namespace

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
    if (batch <= 0) {
        return;
    }
    if (width == 128) {
        const bool fp8_out = (desc_hidden_fp8 != nullptr);
        if (is_edit) {
            if (fp8_out) {
                fused_desc_edit_fwd_bf16_d128_kernel<true, true>
                    <<<static_cast<unsigned int>(batch), 256U, 0, stream>>>(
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
                        desc_hidden_fp8,
                        delta_hidden_fp8,
                        desc_inv_scale,
                        desc_amax_cur,
                        delta_inv_scale,
                        delta_amax_cur
                    );
            } else {
                fused_desc_edit_fwd_bf16_d128_kernel<true, false>
                    <<<static_cast<unsigned int>(batch), 256U, 0, stream>>>(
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
                        nullptr,
                        nullptr,
                        nullptr,
                        nullptr
                    );
            }
        } else {
            if (fp8_out) {
                fused_desc_edit_fwd_bf16_d128_kernel<false, true>
                    <<<static_cast<unsigned int>(batch), 256U, 0, stream>>>(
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
                        nullptr,
                        nullptr,
                        nullptr,
                        desc_pre_out,
                        desc_hidden_fp8,
                        nullptr,
                        desc_inv_scale,
                        desc_amax_cur,
                        nullptr,
                        nullptr
                    );
            } else {
                fused_desc_edit_fwd_bf16_d128_kernel<false, false>
                    <<<static_cast<unsigned int>(batch), 256U, 0, stream>>>(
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
                        nullptr,
                        nullptr,
                        nullptr,
                        desc_pre_out,
                        desc_hidden_out,
                        nullptr,
                        nullptr,
                        nullptr,
                        nullptr,
                        nullptr
                    );
            }
        }
        return;
    }
    if (is_edit) {
        fused_desc_edit_fwd_kernel<__nv_bfloat16, true>
            <<<static_cast<unsigned int>(batch), static_cast<unsigned int>(width), 0, stream>>>(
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
                width
            );
    } else {
        fused_desc_edit_fwd_kernel<__nv_bfloat16, false>
            <<<static_cast<unsigned int>(batch), static_cast<unsigned int>(width), 0, stream>>>(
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
                nullptr,
                nullptr,
                nullptr,
                desc_pre_out,
                desc_hidden_out,
                nullptr,
                width
            );
    }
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
    if (is_edit) {
        fused_desc_edit_fwd_kernel<float, true>
            <<<static_cast<unsigned int>(batch), static_cast<unsigned int>(width), 0, stream>>>(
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
                w_count,
                w_red,
                b_edit,
                desc_pre_out,
                desc_hidden_out,
                delta_hidden_out,
                width
            );
    } else {
        fused_desc_edit_fwd_kernel<float, false>
            <<<static_cast<unsigned int>(batch), static_cast<unsigned int>(width), 0, stream>>>(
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
                nullptr,
                nullptr,
                nullptr,
                desc_pre_out,
                desc_hidden_out,
                nullptr,
                width
            );
    }
}

}  // namespace hydra3::kernels
