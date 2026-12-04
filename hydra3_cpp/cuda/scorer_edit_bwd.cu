#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

#include "detail/mxfp8_common.cuh"
#include "detail/scorer_common.cuh"
#include "hydra3/config.hpp"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

using detail::desc_i8_at;
using detail::dgelu_for;
using detail::from_f32;
using detail::to_f32;

// Vectorized bf16x2 backward kernel for D == 128 (64 threads/CTA = 2 warps,
// 2 columns per thread, 1 CTA per batch item for zero variable-lc load imbalance).
template <bool kIsEdit>
__global__ void __launch_bounds__(64) fused_desc_edit_bwd_bf16_d128_kernel(
    const std::int8_t* __restrict__ desc_i8,
    const std::uint32_t* __restrict__ offsets,
    const std::uint8_t* __restrict__ legal_count,
    const __nv_bfloat16* __restrict__ tokens,
    const __nv_bfloat16* __restrict__ tile_all,
    const __nv_bfloat16* __restrict__ w_count,
    const __nv_bfloat16* __restrict__ w_red,
    const __nv_bfloat16* __restrict__ b_edit,
    const __nv_bfloat16* __restrict__ desc_pre,
    const __nv_bfloat16* __restrict__ d_desc_hidden,
    const __nv_bfloat16* __restrict__ d_delta_hidden,
    __nv_bfloat16* __restrict__ d_tile_all,
    __nv_bfloat16* __restrict__ d_seat_proj,
    __nv_bfloat16* __restrict__ d_global_term,
    PackedScorerGradsF32 shared_grads,
    int batch
) {
    constexpr int W = 128;
    constexpr int W2 = 64;
    constexpr int kTileCols = kIsEdit ? (3 * W) : (2 * W);
    constexpr int kTileCols2 = kIsEdit ? (3 * W2) : (2 * W2);

    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch) {
        return;
    }
    const int c2 = static_cast<int>(threadIdx.x);  // 0..63
    const int lc = static_cast<int>(legal_count[b]);

    __nv_bfloat16* d_tile_b = d_tile_all +
        static_cast<std::size_t>(b) * static_cast<std::size_t>(kTileFaces) *
            static_cast<std::size_t>(kTileCols);
    auto* d_tile_v2 = reinterpret_cast<__nv_bfloat162*>(d_tile_b);
    auto* d_seat_v2 = reinterpret_cast<__nv_bfloat162*>(
        d_seat_proj + static_cast<std::size_t>(b) * static_cast<std::size_t>(kSeatTokens) * W
    );
    auto* d_glob_v2 =
        reinterpret_cast<__nv_bfloat162*>(d_global_term + static_cast<std::size_t>(b) * W);

    // Block-exclusive 16B zero-init of d_tile_all[b].
    {
        constexpr int kTotalU4 = (kTileFaces * kTileCols) >> 3;
        auto* dt_u4 = reinterpret_cast<uint4*>(d_tile_b);
        const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
        for (int i = c2; i < kTotalU4; i += 64) {
            dt_u4[i] = z4;
        }
    }

    if (lc <= 0) {
        const __nv_bfloat162 z2 = __floats2bfloat162_rn(0.0f, 0.0f);
#pragma unroll
        for (int s = 0; s < kSeatTokens; ++s) {
            d_seat_v2[s * W2 + c2] = z2;
        }
        d_glob_v2[c2] = z2;
        return;
    }

    __shared__ float s_own_cnt[kIsEdit ? kTileFaces : 1];
    __shared__ float s_own_red[kIsEdit ? kTileFaces : 1];
    __shared__ float2 s_shg[32][W2];  // 16 KiB: 2 columns per thread, zero bank conflicts
    if constexpr (kIsEdit) {
        if (c2 < kTileFaces) {
            const std::size_t tok_base =
                (static_cast<std::size_t>(b) * static_cast<std::size_t>(kTokenCount) +
                 static_cast<std::size_t>(c2)) *
                static_cast<std::size_t>(kTokenWidth);
            s_own_cnt[c2] =
                fminf(fmaxf(to_f32(tokens[tok_base + 0U]), 0.0f), static_cast<float>(kMaxOwnCount));
            s_own_red[c2] = fminf(fmaxf(to_f32(tokens[tok_base + 1U]), 0.0f), 1.0f);
        }
    }
    const float2 zf2 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int s = 0; s < 32; ++s) {
        s_shg[s][c2] = zf2;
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
        float2 v = s_shg[slot][c2];
        v.x += g0;
        v.y += g1;
        s_shg[slot][c2] = v;
    };

    const float2 wc_v = kIsEdit ? ld2(reinterpret_cast<const __nv_bfloat162*>(w_count) + c2) : zf2;
    const float2 wr_v = kIsEdit ? ld2(reinterpret_cast<const __nv_bfloat162*>(w_red) + c2) : zf2;
    const float2 be_v = kIsEdit ? ld2(reinterpret_cast<const __nv_bfloat162*>(b_edit) + c2) : zf2;

    const auto* tile_v2 = reinterpret_cast<const __nv_bfloat162*>(
        tile_all +
        static_cast<std::size_t>(b) * static_cast<std::size_t>(kTileFaces) *
            static_cast<std::size_t>(kTileCols)
    );
    const auto* desc_v = reinterpret_cast<const uint4*>(desc_i8);
    const auto* dpre_v2 = reinterpret_cast<const __nv_bfloat162*>(desc_pre);
    const auto* ddh_v2 = reinterpret_cast<const __nv_bfloat162*>(d_desc_hidden);
    const auto* ddl_v2 = reinterpret_cast<const __nv_bfloat162*>(d_delta_hidden);

    float ag0 = 0.0f, ag1 = 0.0f;
    float as00 = 0.0f, as01 = 0.0f;
    float as10 = 0.0f, as11 = 0.0f;
    float as20 = 0.0f, as21 = 0.0f;
    float as30 = 0.0f, as31 = 0.0f;
    const std::uint32_t row_off = offsets[b];

    for (int k = 0; k < lc; ++k) {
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

        const std::size_t r2 = r * W2 + static_cast<std::size_t>(c2);
        const float2 dy2 = ld2(ddh_v2 + r2);
        const float2 zp2 = ld2(dpre_v2 + r2);
        const float g0 = dy2.x * dgelu_for<__nv_bfloat16>(zp2.x);
        const float g1 = dy2.y * dgelu_for<__nv_bfloat16>(zp2.y);

        ag0 += g0;
        ag1 += g1;
        add_sh2(kind, g0, g1);
        if (src_ok) {
            if (src_raw == 0) {
                as00 += g0;
                as01 += g1;
            } else if (src_raw == 1) {
                as10 += g0;
                as11 += g1;
            } else if (src_raw == 2) {
                as20 += g0;
                as21 += g1;
            } else {
                as30 += g0;
                as31 += g1;
            }
        } else {
            add_sh2(13, g0, g1);
        }
        if (pri_ok) {
            add_tile2(pri_raw * kTileCols2 + c2, g0, g1);
        } else {
            add_sh2(14, g0, g1);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (rem_ok[j]) {
                add_tile2(rem[j] * kTileCols2 + W2 + c2, g0, g1);
            }
        }
        if (pri_red)
            add_sh2(15 + 0, g0, g1);
        if (drawn)
            add_sh2(15 + 1, g0, g1);
        if (riichi)
            add_sh2(15 + 2, g0, g1);
        if (claim)
            add_sh2(15 + 3, g0, g1);
        if (src_ok)
            add_sh2(15 + 4, g0, g1);
        if (pri_ok)
            add_sh2(15 + 5, g0, g1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (rem_ok[j])
                add_sh2(15 + 6 + j, g0, g1);
            if (rem_red[j] != 0)
                add_sh2(15 + 10 + j, g0, g1);
        }

        if constexpr (kIsEdit) {
            const float2 gdh = ld2(ddl_v2 + r2);
            const std::uint32_t rem_pack =
                (rem_ok[0] ? static_cast<std::uint32_t>(rem[0]) : 0xFFU) |
                ((rem_ok[1] ? static_cast<std::uint32_t>(rem[1]) : 0xFFU) << 8) |
                ((rem_ok[2] ? static_cast<std::uint32_t>(rem[2]) : 0xFFU) << 16) |
                ((rem_ok[3] ? static_cast<std::uint32_t>(rem[3]) : 0xFFU) << 24);
            const std::uint32_t red_mask = (rem_red[0] ? 1U : 0U) | (rem_red[1] ? 2U : 0U) |
                (rem_red[2] ? 4U : 0U) | (rem_red[3] ? 8U : 0U);
#pragma unroll 1
            for (int i = 0; i < 4; ++i) {
                const std::uint32_t f_u = (rem_pack >> (i * 8)) & 0xFFU;
                if (f_u == 0xFFU) {
                    continue;
                }
                bool dup = false;
                int rem_cnt = 0;
                int rem_red_sum = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const std::uint32_t fj = (rem_pack >> (j * 8)) & 0xFFU;
                    if (fj == f_u) {
                        if (j < i) {
                            dup = true;
                        } else {
                            ++rem_cnt;
                            rem_red_sum += static_cast<int>((red_mask >> j) & 1U);
                        }
                    }
                }
                if (dup) {
                    continue;
                }
                const int f = static_cast<int>(f_u);
                const float bc = s_own_cnt[f];
                const float br = s_own_red[f];
                const float ac = fminf(
                    fmaxf(bc - static_cast<float>(rem_cnt), 0.0f),
                    static_cast<float>(kMaxOwnCount)
                );
                const float ar = fminf(fmaxf(br - static_cast<float>(rem_red_sum), 0.0f), 1.0f);
                const int tidx2 = f * kTileCols2 + 2 * W2 + c2;
                const float2 tv = ld2(tile_v2 + tidx2);
                const float b0 = tv.x + be_v.x;
                const float b1 = tv.y + be_v.y;
                const float ga0 = gdh.x * dgelu_for<__nv_bfloat16>(b0 + ac * wc_v.x + ar * wr_v.x);
                const float gb0 = -gdh.x * dgelu_for<__nv_bfloat16>(b0 + bc * wc_v.x + br * wr_v.x);
                const float ga1 = gdh.y * dgelu_for<__nv_bfloat16>(b1 + ac * wc_v.y + ar * wr_v.y);
                const float gb1 = -gdh.y * dgelu_for<__nv_bfloat16>(b1 + bc * wc_v.y + br * wr_v.y);
                const float gbase0 = ga0 + gb0;
                const float gbase1 = ga1 + gb1;
                add_tile2(tidx2, gbase0, gbase1);
                add_sh2(29, ga0 * ac + gb0 * bc, ga1 * ac + gb1 * bc);
                add_sh2(30, ga0 * ar + gb0 * br, ga1 * ar + gb1 * br);
                add_sh2(31, gbase0, gbase1);
            }
        }
    }

    d_seat_v2[0 * W2 + c2] = __floats2bfloat162_rn(as00, as01);
    d_seat_v2[1 * W2 + c2] = __floats2bfloat162_rn(as10, as11);
    d_seat_v2[2 * W2 + c2] = __floats2bfloat162_rn(as20, as21);
    d_seat_v2[3 * W2 + c2] = __floats2bfloat162_rn(as30, as31);
    d_glob_v2[c2] = __floats2bfloat162_rn(ag0, ag1);

    auto flush2 = [&](int slot, float* dst_base) {
        const float2 v = s_shg[slot][c2];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        if (v.x != 0.0f || v.y != 0.0f) {
            asm volatile("red.global.v2.f32.add [%0], {%1, %2};\n"
                         :
                         : "l"(dst_base + 2 * c2), "f"(v.x), "f"(v.y)
                         : "memory");
        }
#else
        if (v.x != 0.0f) {
            atomicAdd(dst_base + 2 * c2 + 0, v.x);
        }
        if (v.y != 0.0f) {
            atomicAdd(dst_base + 2 * c2 + 1, v.y);
        }
#endif
    };
    for (int k = 0; k < kActionKindCount; ++k) {
        flush2(k, shared_grads.d_kind_table + k * W);
    }
    flush2(13, shared_grads.d_null_seat_proj);
    flush2(14, shared_grads.d_null_prim);
    for (int s = 0; s < 14; ++s) {
        flush2(15 + s, shared_grads.d_w_scal_t + s * W);
    }
    if constexpr (kIsEdit) {
        flush2(29, shared_grads.d_w_count);
        flush2(30, shared_grads.d_w_red);
        flush2(31, shared_grads.d_b_edit);
    }
}

// Backward kernels for the fused descriptor and sparse edit passes.

// Layout of the 32 shared-gradient slots inside CTA SMEM [32][128]:
//   0..12 : d_kind_table[0..12]
//   13    : d_null_seat_proj
//   14    : d_null_prim
//   15..28: d_w_scal_t[0..13]
//   29    : d_w_count
//   30    : d_w_red
//   31    : d_b_edit
template <typename T, bool kIsEdit>
__global__ void __launch_bounds__(256) fused_desc_edit_bwd_kernel(
    const std::int8_t* __restrict__ desc_i8,
    const std::uint32_t* __restrict__ offsets,
    const std::uint8_t* __restrict__ legal_count,
    const T* __restrict__ tokens,
    const T* __restrict__ tile_all,
    const T* __restrict__ w_count,
    const T* __restrict__ w_red,
    const T* __restrict__ b_edit,
    const T* __restrict__ desc_pre,
    const T* __restrict__ d_desc_hidden,
    const T* __restrict__ d_delta_hidden,
    T* __restrict__ d_tile_all,
    T* __restrict__ d_seat_proj,
    T* __restrict__ d_global_term,
    PackedScorerGradsF32 shared_grads,
    int batch,
    int width
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 256 + tid;
    const int tile_cols = kIsEdit ? (3 * width) : (2 * width);
    const T zero_t = from_f32<T>(0.0f);

    __shared__ float s_own_cnt[kTileFaces];
    __shared__ float s_own_red[kTileFaces];
    __shared__ float s_shg[32][128];  // 16 KiB: CTA-local FP32 accumulator for D <= 128

    const bool use_smem_acc = (width <= 128);
    if (use_smem_acc) {
#pragma unroll
        for (int s = 0; s < 32; ++s) {
            s_shg[s][tid] = 0.0f;
        }
    }

    const float wc_val = (kIsEdit && col < width) ? to_f32(w_count[col]) : 0.0f;
    const float wr_val = (kIsEdit && col < width) ? to_f32(w_red[col]) : 0.0f;
    const float be_val = (kIsEdit && col < width) ? to_f32(b_edit[col]) : 0.0f;
    const auto* desc_v = reinterpret_cast<const uint4*>(desc_i8);

    auto add_shared = [&](int slot, float* direct_ptr, float val) {
        if (use_smem_acc) {
            s_shg[slot][tid] += val;
        } else {
            atomicAdd(direct_ptr, val);
        }
    };

    for (int b = static_cast<int>(blockIdx.x); b < batch; b += static_cast<int>(gridDim.x)) {
        T* d_tile_b = d_tile_all +
            static_cast<std::size_t>(b) * static_cast<std::size_t>(kTileFaces) *
                static_cast<std::size_t>(tile_cols);
        T* d_seat_b = d_seat_proj +
            static_cast<std::size_t>(b) * static_cast<std::size_t>(kSeatTokens) *
                static_cast<std::size_t>(width);
        T* d_glob_b = d_global_term + static_cast<std::size_t>(b) * static_cast<std::size_t>(width);

        const int lc = static_cast<int>(legal_count[b]);
        // Block-exclusive vectorized zero-init of d_tile_all[b] and s_own load before 1 sync.
        bool need_sync = false;
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            if (gridDim.y == 1U && (width & 7) == 0) {
                const int total_u4 = (kTileFaces * tile_cols) >> 3;
                auto* dt_u4 = reinterpret_cast<uint4*>(d_tile_b);
                const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
                for (int i = tid; i < total_u4; i += width) {
                    dt_u4[i] = z4;
                }
                need_sync = (lc > 0);
            } else if (col < width) {
                for (int f = 0; f < kTileFaces; ++f) {
                    d_tile_b[f * tile_cols + col] = zero_t;
                    d_tile_b[f * tile_cols + width + col] = zero_t;
                    if constexpr (kIsEdit) {
                        d_tile_b[f * tile_cols + 2 * width + col] = zero_t;
                    }
                }
            }
        } else if (col < width) {
            for (int f = 0; f < kTileFaces; ++f) {
                d_tile_b[f * tile_cols + col] = zero_t;
                d_tile_b[f * tile_cols + width + col] = zero_t;
                if constexpr (kIsEdit) {
                    d_tile_b[f * tile_cols + 2 * width + col] = zero_t;
                }
            }
        }

        if (lc <= 0) {
            if (col < width) {
                for (int s = 0; s < kSeatTokens; ++s) {
                    d_seat_b[s * width + col] = zero_t;
                }
                d_glob_b[col] = zero_t;
            }
            continue;
        }

        if constexpr (kIsEdit) {
            if (tid < kTileFaces) {
                const std::size_t tok_base =
                    (static_cast<std::size_t>(b) * static_cast<std::size_t>(kTokenCount) +
                     static_cast<std::size_t>(tid)) *
                    static_cast<std::size_t>(kTokenWidth);
                s_own_cnt[tid] = fminf(
                    fmaxf(to_f32(tokens[tok_base + 0U]), 0.0f),
                    static_cast<float>(kMaxOwnCount)
                );
                s_own_red[tid] = fminf(fmaxf(to_f32(tokens[tok_base + 1U]), 0.0f), 1.0f);
            }
            need_sync = true;
        }
        if (need_sync) {
            __syncthreads();
        }

        if (col < width) {
            const T* tile_b = tile_all +
                static_cast<std::size_t>(b) * static_cast<std::size_t>(kTileFaces) *
                    static_cast<std::size_t>(tile_cols);
            float acc_glob = 0.0f;
            float acc_seat0 = 0.0f;
            float acc_seat1 = 0.0f;
            float acc_seat2 = 0.0f;
            float acc_seat3 = 0.0f;
            const std::uint32_t row_off = offsets[b];

            for (int k = 0; k < lc; ++k) {
                const std::size_t r =
                    static_cast<std::size_t>(row_off) + static_cast<std::size_t>(k);
                // Broadcast all 16 descriptor bytes via one uniform 128-bit L1 load (zero barriers).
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

                const std::size_t r_idx =
                    r * static_cast<std::size_t>(width) + static_cast<std::size_t>(col);
                const float g_acc =
                    to_f32(d_desc_hidden[r_idx]) * dgelu_for<T>(to_f32(desc_pre[r_idx]));
                acc_glob += g_acc;
                add_shared(kind, shared_grads.d_kind_table + kind * width + col, g_acc);
                if (src_ok) {
                    if (src_raw == 0) {
                        acc_seat0 += g_acc;
                    } else if (src_raw == 1) {
                        acc_seat1 += g_acc;
                    } else if (src_raw == 2) {
                        acc_seat2 += g_acc;
                    } else {
                        acc_seat3 += g_acc;
                    }
                } else {
                    add_shared(13, shared_grads.d_null_seat_proj + col, g_acc);
                }
                if (pri_ok) {
                    const int tidx = pri_raw * tile_cols + col;
                    d_tile_b[tidx] = from_f32<T>(to_f32(d_tile_b[tidx]) + g_acc);
                } else {
                    add_shared(14, shared_grads.d_null_prim + col, g_acc);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (rem_ok[j]) {
                        const int tidx = rem[j] * tile_cols + width + col;
                        d_tile_b[tidx] = from_f32<T>(to_f32(d_tile_b[tidx]) + g_acc);
                    }
                }
                if (pri_red) {
                    add_shared(15 + 0, shared_grads.d_w_scal_t + 0 * width + col, g_acc);
                }
                if (drawn) {
                    add_shared(15 + 1, shared_grads.d_w_scal_t + 1 * width + col, g_acc);
                }
                if (riichi) {
                    add_shared(15 + 2, shared_grads.d_w_scal_t + 2 * width + col, g_acc);
                }
                if (claim) {
                    add_shared(15 + 3, shared_grads.d_w_scal_t + 3 * width + col, g_acc);
                }
                if (src_ok) {
                    add_shared(15 + 4, shared_grads.d_w_scal_t + 4 * width + col, g_acc);
                }
                if (pri_ok) {
                    add_shared(15 + 5, shared_grads.d_w_scal_t + 5 * width + col, g_acc);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (rem_ok[j]) {
                        add_shared(
                            15 + 6 + j,
                            shared_grads.d_w_scal_t + (6 + j) * width + col,
                            g_acc
                        );
                    }
                    if (rem_red[j] != 0) {
                        add_shared(
                            15 + 10 + j,
                            shared_grads.d_w_scal_t + (10 + j) * width + col,
                            g_acc
                        );
                    }
                }

                if constexpr (kIsEdit) {
                    const float g_dh = to_f32(d_delta_hidden[r_idx]);
                    // Pack the 4 removed tile faces (0..33 or 0xFF if unused) and red flags into
                    // two scalar registers so the non-unrolled loop stays 100% spill-free.
                    const std::uint32_t rem_pack =
                        (rem_ok[0] ? static_cast<std::uint32_t>(rem[0]) : 0xFFU) |
                        ((rem_ok[1] ? static_cast<std::uint32_t>(rem[1]) : 0xFFU) << 8) |
                        ((rem_ok[2] ? static_cast<std::uint32_t>(rem[2]) : 0xFFU) << 16) |
                        ((rem_ok[3] ? static_cast<std::uint32_t>(rem[3]) : 0xFFU) << 24);
                    const std::uint32_t red_mask = (rem_red[0] ? 1U : 0U) | (rem_red[1] ? 2U : 0U) |
                        (rem_red[2] ? 4U : 0U) | (rem_red[3] ? 8U : 0U);
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        const std::uint32_t f_u = (rem_pack >> (i * 8)) & 0xFFU;
                        if (f_u == 0xFFU) {
                            continue;
                        }
                        bool dup = false;
                        int rem_cnt = 0;
                        int rem_red_sum = 0;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const std::uint32_t fj = (rem_pack >> (j * 8)) & 0xFFU;
                            if (fj == f_u) {
                                if (j < i) {
                                    dup = true;
                                } else {
                                    ++rem_cnt;
                                    rem_red_sum += static_cast<int>((red_mask >> j) & 1U);
                                }
                            }
                        }
                        if (dup) {
                            continue;
                        }
                        const int f = static_cast<int>(f_u);
                        const float bc = s_own_cnt[f];
                        const float br = s_own_red[f];
                        const float ac = fminf(
                            fmaxf(bc - static_cast<float>(rem_cnt), 0.0f),
                            static_cast<float>(kMaxOwnCount)
                        );
                        const float ar =
                            fminf(fmaxf(br - static_cast<float>(rem_red_sum), 0.0f), 1.0f);
                        const float base = to_f32(tile_b[f * tile_cols + 2 * width + col]) + be_val;
                        const float after_pre = base + ac * wc_val + ar * wr_val;
                        const float before_pre = base + bc * wc_val + br * wr_val;
                        const float ga = g_dh * dgelu_for<T>(after_pre);
                        const float gb = -g_dh * dgelu_for<T>(before_pre);
                        const float g_base = ga + gb;
                        const int tidx = f * tile_cols + 2 * width + col;
                        d_tile_b[tidx] = from_f32<T>(to_f32(d_tile_b[tidx]) + g_base);
                        add_shared(29, shared_grads.d_w_count + col, ga * ac + gb * bc);
                        add_shared(30, shared_grads.d_w_red + col, ga * ar + gb * br);
                        add_shared(31, shared_grads.d_b_edit + col, g_base);
                    }
                }
            }

            d_seat_b[0 * width + col] = from_f32<T>(acc_seat0);
            d_seat_b[1 * width + col] = from_f32<T>(acc_seat1);
            d_seat_b[2 * width + col] = from_f32<T>(acc_seat2);
            d_seat_b[3 * width + col] = from_f32<T>(acc_seat3);
            d_glob_b[col] = from_f32<T>(acc_glob);
        }
        if constexpr (kIsEdit) {
            __syncthreads();
        }
    }

    // Flush CTA-accumulated shared gradients once per persistent CTA.
    if (use_smem_acc && col < width) {
        for (int k = 0; k < kActionKindCount; ++k) {
            const float v = s_shg[k][tid];
            if (v != 0.0f) {
                atomicAdd(shared_grads.d_kind_table + k * width + col, v);
            }
        }
        if (s_shg[13][tid] != 0.0f) {
            atomicAdd(shared_grads.d_null_seat_proj + col, s_shg[13][tid]);
        }
        if (s_shg[14][tid] != 0.0f) {
            atomicAdd(shared_grads.d_null_prim + col, s_shg[14][tid]);
        }
        for (int s = 0; s < 14; ++s) {
            const float v = s_shg[15 + s][tid];
            if (v != 0.0f) {
                atomicAdd(shared_grads.d_w_scal_t + s * width + col, v);
            }
        }
        if constexpr (kIsEdit) {
            if (s_shg[29][tid] != 0.0f) {
                atomicAdd(shared_grads.d_w_count + col, s_shg[29][tid]);
            }
            if (s_shg[30][tid] != 0.0f) {
                atomicAdd(shared_grads.d_w_red + col, s_shg[30][tid]);
            }
            if (s_shg[31][tid] != 0.0f) {
                atomicAdd(shared_grads.d_b_edit + col, s_shg[31][tid]);
            }
        }
    }
}

}  // namespace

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
    if (batch <= 0) {
        return;
    }
    if (width == 128) {
        static std::once_flag once;
        if (!detail::stream_is_capturing(stream)) {
            std::call_once(once, []() {
                detail::set_smem_carveout_100(
                    reinterpret_cast<const void*>(fused_desc_edit_bwd_bf16_d128_kernel<true>)
                );
                detail::set_smem_carveout_100(
                    reinterpret_cast<const void*>(fused_desc_edit_bwd_bf16_d128_kernel<false>)
                );
            });
        }
        if (is_edit) {
            fused_desc_edit_bwd_bf16_d128_kernel<true>
                <<<static_cast<unsigned int>(batch), 64U, 0, stream>>>(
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
                    batch
                );
        } else {
            fused_desc_edit_bwd_bf16_d128_kernel<false>
                <<<static_cast<unsigned int>(batch), 64U, 0, stream>>>(
                    desc_i8,
                    offsets,
                    legal_count,
                    tokens_bf16,
                    tile_all,
                    nullptr,
                    nullptr,
                    nullptr,
                    desc_pre,
                    d_desc_hidden,
                    nullptr,
                    d_tile_all,
                    d_seat_proj,
                    d_global_term,
                    shared_grads,
                    batch
                );
        }
        return;
    }
    const dim3 grid(
        static_cast<unsigned int>(batch),
        (static_cast<unsigned int>(width) + 255U) / 256U
    );
    const unsigned int threads = (width > 256) ? 256U : static_cast<unsigned int>(width);
    if (is_edit) {
        fused_desc_edit_bwd_kernel<__nv_bfloat16, true><<<grid, threads, 0, stream>>>(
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
            batch,
            width
        );
    } else {
        fused_desc_edit_bwd_kernel<__nv_bfloat16, false><<<grid, threads, 0, stream>>>(
            desc_i8,
            offsets,
            legal_count,
            tokens_bf16,
            tile_all,
            nullptr,
            nullptr,
            nullptr,
            desc_pre,
            d_desc_hidden,
            nullptr,
            d_tile_all,
            d_seat_proj,
            d_global_term,
            shared_grads,
            batch,
            width
        );
    }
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
    const dim3 grid(
        static_cast<unsigned int>(batch),
        (static_cast<unsigned int>(width) + 255U) / 256U
    );
    const unsigned int threads = (width > 256) ? 256U : static_cast<unsigned int>(width);
    if (is_edit) {
        fused_desc_edit_bwd_kernel<float, true><<<grid, threads, 0, stream>>>(
            desc_i8,
            offsets,
            legal_count,
            tokens_fp32,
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
            batch,
            width
        );
    } else {
        fused_desc_edit_bwd_kernel<float, false><<<grid, threads, 0, stream>>>(
            desc_i8,
            offsets,
            legal_count,
            tokens_fp32,
            tile_all,
            nullptr,
            nullptr,
            nullptr,
            desc_pre,
            d_desc_hidden,
            nullptr,
            d_tile_all,
            d_seat_proj,
            d_global_term,
            shared_grads,
            batch,
            width
        );
    }
}

}  // namespace hydra3::kernels
