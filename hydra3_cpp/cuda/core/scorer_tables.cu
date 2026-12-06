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

using detail::from_f32;
using detail::to_f32;

template <typename T>
__global__ void build_role_table_kernel(
    const T* __restrict__ suit,
    const T* __restrict__ rank,
    const T* __restrict__ honor,
    const T* __restrict__ seat,
    const T* __restrict__ match,
    T* __restrict__ out,
    int width
) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = kTokenCount * width;
    if (idx >= total) {
        return;
    }
    const int tok = idx / width;
    const int col = idx - tok * width;
    if (tok < 27) {
        const int s = tok / 9;
        const int r = tok - s * 9;
        out[idx] = from_f32<T>(to_f32(suit[s * width + col]) + to_f32(rank[r * width + col]));
    } else if (tok < 34) {
        out[idx] = honor[(tok - 27) * width + col];
    } else if (tok < 38) {
        out[idx] = seat[(tok - 34) * width + col];
    } else {
        out[idx] = match[col];
    }
}

template <typename T>
__global__ void pack_scorer_weights_kernel(
    const T* __restrict__ desc_w0,
    const T* __restrict__ edit_w0,
    bool is_edit,
    int width,
    T* __restrict__ w_tile_all,
    T* __restrict__ w_seat,
    T* __restrict__ w_global,
    T* __restrict__ w_kind,
    T* __restrict__ w_scal_t,
    T* __restrict__ w_count,
    T* __restrict__ w_red
) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = width * width;
    const int desc_stride = 6 * width + 14;
    if (idx < total) {
        const int row = idx / width;
        const int col = idx - row * width;
        const T* drow =
            desc_w0 + static_cast<std::size_t>(row) * static_cast<std::size_t>(desc_stride);
        w_kind[idx] = drow[0 * width + col];
        w_seat[idx] = drow[1 * width + col];
        w_tile_all[idx] = drow[2 * width + col];  // w_prim
        w_tile_all[total + idx] = drow[3 * width + col];  // w_rem
        w_global[row * (2 * width) + col] = drow[4 * width + col];  // w_match
        w_global[row * (2 * width) + width + col] = drow[5 * width + col];  // w_actor
        if (is_edit && edit_w0 != nullptr) {
            const int edit_stride = width + 2;
            w_tile_all[2 * total + idx] = edit_w0
                [static_cast<std::size_t>(row) * static_cast<std::size_t>(edit_stride) +
                 static_cast<std::size_t>(col)];
        }
        if (col < 14) {
            w_scal_t[col * width + row] = drow[6 * width + col];
        }
        if (col == 0 && is_edit && edit_w0 != nullptr) {
            const int edit_stride = width + 2;
            const std::size_t eb =
                static_cast<std::size_t>(row) * static_cast<std::size_t>(edit_stride);
            w_count[row] = from_f32<T>(
                to_f32(edit_w0[eb + static_cast<std::size_t>(width)]) *
                (1.0f / static_cast<float>(kMaxOwnCount))
            );
            w_red[row] = edit_w0[eb + static_cast<std::size_t>(width + 1)];
        }
    }
}

// Build the small projected tables: kind_table[13, D] from kind_w times w_kind
// transpose, null_seat_proj[D] from null_seat times w_seat transpose, and
// null_prim[D] from null_tile times w_prim transpose. The grid has 15 blocks
// (0..12 for the kind rows, 13 for null_seat, and 14 for null_prim), and blockDim
// is D (128).
// Coalesced multi-CTA BF16 projection for width divisible by 8: 4 warps/CTA
// (1 warp per output row), coalesced 16B uint4 loads along columns. Section 0
// reads w_kind[row, :] ONCE across all 13 kind rows (13x less w_kind traffic);
// sections 1 and 2 compute null_seat_proj and null_prim across 3*(width/4) CTAs.
__device__ __forceinline__ float dot_u4_bf16_f32(
    float2 w0,
    float2 w1,
    float2 w2,
    float2 w3,
    uint4 v_raw
) {
    const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.x));
    const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.y));
    const float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.z));
    const float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.w));
    return fmaf(
        w0.x,
        v0.x,
        fmaf(
            w0.y,
            v0.y,
            fmaf(
                w1.x,
                v1.x,
                fmaf(w1.y, v1.y, fmaf(w2.x, v2.x, fmaf(w2.y, v2.y, fmaf(w3.x, v3.x, w3.y * v3.y))))
            )
        )
    );
}

__device__ __forceinline__ float warp_sum_tbl(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, off);
    }
    return v;
}

__global__ __launch_bounds__(128) void project_small_scorer_tables_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ kind_w,
    const __nv_bfloat16* __restrict__ w_kind,
    const __nv_bfloat16* __restrict__ null_seat,
    const __nv_bfloat16* __restrict__ w_seat,
    const __nv_bfloat16* __restrict__ null_tile,
    const __nv_bfloat16* __restrict__ w_prim,
    int width,
    int row_blocks,
    __nv_bfloat16* __restrict__ kind_table,
    __nv_bfloat16* __restrict__ null_seat_proj,
    __nv_bfloat16* __restrict__ null_prim
) {
    const int section = static_cast<int>(blockIdx.x) / row_blocks;
    const int blk_in_sec = static_cast<int>(blockIdx.x) - section * row_blocks;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = blk_in_sec * 4 + warp;
    if (row >= width) {
        return;
    }
    const int w8 = width >> 3;
    const auto w8_u = static_cast<std::size_t>(w8);
    const auto row_u = static_cast<std::size_t>(row);

    if (section == 0) {
        const auto* wk_row = reinterpret_cast<const uint4*>(w_kind) + row_u * w8_u;
        const auto* kw_u4 = reinterpret_cast<const uint4*>(kind_w);
        float acc[kActionKindCount];
#pragma unroll
        for (int k = 0; k < kActionKindCount; ++k) {
            acc[k] = 0.0f;
        }
        for (int c8 = lane; c8 < w8; c8 += 32) {
            const uint4 wv = __ldg(wk_row + c8);
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
#pragma unroll
            for (int k = 0; k < kActionKindCount; ++k) {
                const uint4 kv = __ldg(
                    kw_u4 + static_cast<std::size_t>(k) * w8_u + static_cast<std::size_t>(c8)
                );
                acc[k] += dot_u4_bf16_f32(w0, w1, w2, w3, kv);
            }
        }
        const auto w_u = static_cast<std::size_t>(width);
#pragma unroll
        for (int k = 0; k < kActionKindCount; ++k) {
            const float s = warp_sum_tbl(acc[k]);
            if (lane == 0) {
                kind_table[static_cast<std::size_t>(k) * w_u + row_u] = __float2bfloat16(s);
            }
        }
        return;
    }

    const auto* vec_u4 = reinterpret_cast<const uint4*>((section == 1) ? null_seat : null_tile);
    const auto* w_row =
        reinterpret_cast<const uint4*>((section == 1) ? w_seat : w_prim) + row_u * w8_u;
    float acc = 0.0f;
    for (int c8 = lane; c8 < w8; c8 += 32) {
        const uint4 wv = __ldg(w_row + c8);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        acc += dot_u4_bf16_f32(w0, w1, w2, w3, __ldg(vec_u4 + c8));
    }
    acc = warp_sum_tbl(acc);
    if (lane == 0) {
        if (section == 1) {
            null_seat_proj[row] = __float2bfloat16(acc);
        } else {
            null_prim[row] = __float2bfloat16(acc);
        }
    }
}

template <typename T>
__global__ void project_small_scorer_tables_kernel(
    const T* __restrict__ kind_w,
    const T* __restrict__ w_kind,
    const T* __restrict__ null_seat,
    const T* __restrict__ w_seat,
    const T* __restrict__ null_tile,
    const T* __restrict__ w_prim,
    int width,
    T* __restrict__ kind_table,
    T* __restrict__ null_seat_proj,
    T* __restrict__ null_prim
) {
    const int job = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(threadIdx.x);
    if (row >= width) {
        return;
    }
    const T* vec = nullptr;
    const T* w_row = nullptr;
    T* dst = nullptr;
    if (job < kActionKindCount) {
        vec = kind_w + static_cast<std::size_t>(job) * static_cast<std::size_t>(width);
        w_row = w_kind + static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
        dst = kind_table + static_cast<std::size_t>(job) * static_cast<std::size_t>(width) + row;
    } else if (job == kActionKindCount) {
        vec = null_seat;
        w_row = w_seat + static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
        dst = null_seat_proj + row;
    } else {
        vec = null_tile;
        w_row = w_prim + static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
        dst = null_prim + row;
    }
    float acc = 0.0f;
    for (int c = 0; c < width; ++c) {
        acc += to_f32(vec[c]) * to_f32(w_row[c]);
    }
    *dst = from_f32<T>(acc);
}

template <typename T>
__global__ void extract_tiles_and_seats_kernel(
    const T* __restrict__ encoded,
    T* __restrict__ tiles_out,
    T* __restrict__ seats_out,
    int batch,
    int width
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t total =
        static_cast<std::size_t>(batch) * static_cast<std::size_t>(38 * width);
    if (idx >= total) {
        return;
    }
    const std::size_t row_stride = static_cast<std::size_t>(38 * width);
    const std::size_t b = idx / row_stride;
    const std::size_t rem = idx - b * row_stride;
    const std::size_t tok = rem / static_cast<std::size_t>(width);
    const std::size_t col = rem - tok * static_cast<std::size_t>(width);
    const T val = encoded
        [(b * static_cast<std::size_t>(kTokenCount) + tok) * static_cast<std::size_t>(width) + col];
    if (tok < static_cast<std::size_t>(kTileFaces)) {
        tiles_out
            [(b * static_cast<std::size_t>(kTileFaces) + tok) * static_cast<std::size_t>(width) +
             col] = val;
    } else {
        seats_out
            [(b * static_cast<std::size_t>(kSeatTokens) +
              (tok - static_cast<std::size_t>(kTileFaces))) *
                 static_cast<std::size_t>(width) +
             col] = val;
    }
}

// 16-byte uint4 vectorized extraction for BF16 when width is a multiple of 8.
__global__ void extract_tiles_and_seats_bf16_vec4_kernel(
    const __nv_bfloat16* __restrict__ encoded,
    __nv_bfloat16* __restrict__ tiles_out,
    __nv_bfloat16* __restrict__ seats_out,
    int batch,
    int width_vec
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t row_stride = static_cast<std::size_t>(38 * width_vec);
    const std::size_t total = static_cast<std::size_t>(batch) * row_stride;
    if (idx >= total) {
        return;
    }
    const std::size_t b = idx / row_stride;
    const std::size_t rem = idx - b * row_stride;
    const std::size_t tok = rem / static_cast<std::size_t>(width_vec);
    const std::size_t col = rem - tok * static_cast<std::size_t>(width_vec);
    const auto* enc_v = reinterpret_cast<const uint4*>(encoded);
    const uint4 val = enc_v
        [(b * static_cast<std::size_t>(kTokenCount) + tok) * static_cast<std::size_t>(width_vec) +
         col];
    if (tok < static_cast<std::size_t>(kTileFaces)) {
        reinterpret_cast<uint4*>(
            tiles_out
        )[(b * static_cast<std::size_t>(kTileFaces) + tok) * static_cast<std::size_t>(width_vec) +
          col] = val;
    } else {
        reinterpret_cast<uint4*>(
            seats_out
        )[(b * static_cast<std::size_t>(kSeatTokens) +
           (tok - static_cast<std::size_t>(kTileFaces))) *
              static_cast<std::size_t>(width_vec) +
          col] = val;
    }
}

__global__ __launch_bounds__(256) void extract_tiles_fp8_and_seats_bf16_vec4_kernel(
    const __nv_bfloat16* __restrict__ encoded,
    std::uint8_t* __restrict__ tiles_fp8_out,
    __nv_bfloat16* __restrict__ seats_out,
    __nv_bfloat16* __restrict__ global_out,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int batch,
    int width_vec,
    const float* __restrict__ actor_weight
) {
    const float inv_scale = *d_inv_scale;
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const int n_toks = (global_out != nullptr) ? kTokenCount : (kTileFaces + kSeatTokens);
    const std::size_t row_stride = static_cast<std::size_t>(n_toks * width_vec);
    const std::size_t total = static_cast<std::size_t>(batch) * row_stride;
    float local_max = 0.0f;
    if (idx < total) {
        const std::size_t b = idx / row_stride;
        const std::size_t rem = idx - b * row_stride;
        const std::size_t tok = rem / static_cast<std::size_t>(width_vec);
        const std::size_t col = rem - tok * static_cast<std::size_t>(width_vec);
        const bool masked = (actor_weight != nullptr) && (actor_weight[b] <= 0.0f);
        if (masked) {
            if (tok < static_cast<std::size_t>(kTileFaces)) {
                reinterpret_cast<uint2*>(
                    tiles_fp8_out
                )[(b * static_cast<std::size_t>(kTileFaces) + tok) *
                      static_cast<std::size_t>(width_vec) +
                  col] = make_uint2(0U, 0U);
            } else if (tok < static_cast<std::size_t>(kMatchToken)) {
                const uint4 z4 = make_uint4(0U, 0U, 0U, 0U);
                reinterpret_cast<uint4*>(
                    seats_out
                )[(b * static_cast<std::size_t>(kSeatTokens) +
                   (tok - static_cast<std::size_t>(kTileFaces))) *
                      static_cast<std::size_t>(width_vec) +
                  col] = z4;
                if (global_out != nullptr && tok == static_cast<std::size_t>(kSelfSeatToken)) {
                    reinterpret_cast<uint4*>(
                        global_out
                    )[(b * 2U + 1U) * static_cast<std::size_t>(width_vec) + col] = z4;
                }
            } else if (global_out != nullptr) {
                reinterpret_cast<uint4*>(
                    global_out
                )[(b * 2U + 0U) * static_cast<std::size_t>(width_vec) + col] =
                    make_uint4(0U, 0U, 0U, 0U);
            }
        } else {
            const auto* enc_v = reinterpret_cast<const uint4*>(encoded);
            const uint4 val = enc_v
                [(b * static_cast<std::size_t>(kTokenCount) + tok) *
                     static_cast<std::size_t>(width_vec) +
                 col];
            if (tok < static_cast<std::size_t>(kTileFaces)) {
                const float2 f0 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&val.x));
                const float2 f1 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&val.y));
                const float2 f2 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&val.z));
                const float2 f3 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&val.w));
                local_max = fmaxf(
                    fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                    fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))
                );
                const __nv_fp8x2_e4m3 p0(make_float2(f0.x * inv_scale, f0.y * inv_scale));
                const __nv_fp8x2_e4m3 p1(make_float2(f1.x * inv_scale, f1.y * inv_scale));
                const __nv_fp8x2_e4m3 p2(make_float2(f2.x * inv_scale, f2.y * inv_scale));
                const __nv_fp8x2_e4m3 p3(make_float2(f3.x * inv_scale, f3.y * inv_scale));
                const std::uint32_t lo = static_cast<std::uint32_t>(p0.__x) |
                    (static_cast<std::uint32_t>(p1.__x) << 16U);
                const std::uint32_t hi = static_cast<std::uint32_t>(p2.__x) |
                    (static_cast<std::uint32_t>(p3.__x) << 16U);
                reinterpret_cast<uint2*>(
                    tiles_fp8_out
                )[(b * static_cast<std::size_t>(kTileFaces) + tok) *
                      static_cast<std::size_t>(width_vec) +
                  col] = make_uint2(lo, hi);
            } else if (tok < static_cast<std::size_t>(kMatchToken)) {
                reinterpret_cast<uint4*>(
                    seats_out
                )[(b * static_cast<std::size_t>(kSeatTokens) +
                   (tok - static_cast<std::size_t>(kTileFaces))) *
                      static_cast<std::size_t>(width_vec) +
                  col] = val;
                if (global_out != nullptr && tok == static_cast<std::size_t>(kSelfSeatToken)) {
                    reinterpret_cast<uint4*>(
                        global_out
                    )[(b * 2U + 1U) * static_cast<std::size_t>(width_vec) + col] = val;
                }
            } else if (global_out != nullptr) {
                reinterpret_cast<uint4*>(
                    global_out
                )[(b * 2U + 0U) * static_cast<std::size_t>(width_vec) + col] = val;
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFU, local_max, off));
    }
    if ((threadIdx.x & 31U) == 0U && d_amax_cur != nullptr && isfinite(local_max)) {
        const std::uint32_t u = __float_as_uint(local_max);
        if (u > *d_amax_cur) {
            atomicMax(d_amax_cur, u);
        }
    }
}

template <typename T>
void build_role_table_impl(
    const T* suit,
    const T* rank,
    const T* honor,
    const T* seat,
    const T* match,
    T* role_out,
    int width,
    cudaStream_t stream
) {
    const int total = kTokenCount * width;
    constexpr unsigned int kThreads = 256U;
    build_role_table_kernel<<<
        static_cast<unsigned int>((total + 255) / 256),
        kThreads,
        0,
        stream>>>(suit, rank, honor, seat, match, role_out, width);
}

template <typename T, typename PackedT>
void pack_scorer_weights_impl(
    const T* desc_w0,
    const T* kind_w,
    const T* null_seat,
    const T* null_tile,
    const T* edit_w0,
    bool is_edit,
    int width,
    const PackedT& out,
    cudaStream_t stream
) {
    const int total = width * width;
    constexpr unsigned int kThreads = 256U;
    pack_scorer_weights_kernel<<<
        static_cast<unsigned int>((total + 255) / 256),
        kThreads,
        0,
        stream>>>(
        desc_w0,
        edit_w0,
        is_edit,
        width,
        out.w_tile_all,
        out.w_seat,
        out.w_global,
        out.w_kind,
        out.w_scal_t,
        out.w_count,
        out.w_red
    );
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        auto aligned16 = [](const void* p) noexcept {
            return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0U;
        };
        if ((width & 7) == 0 && aligned16(kind_w) && aligned16(out.w_kind) &&
            aligned16(null_seat) && aligned16(out.w_seat) && aligned16(null_tile) &&
            aligned16(out.w_tile_all)) {
            const int row_blocks = (width + 3) / 4;
            project_small_scorer_tables_bf16_vec8_kernel<<<
                static_cast<unsigned int>(3 * row_blocks),
                128U,
                0,
                stream>>>(
                kind_w,
                out.w_kind,
                null_seat,
                out.w_seat,
                null_tile,
                out.w_tile_all,
                width,
                row_blocks,
                out.kind_table,
                out.null_seat_proj,
                out.null_prim
            );
            return;
        }
    }
    project_small_scorer_tables_kernel<<<
        kActionKindCount + 2,
        static_cast<unsigned int>(width),
        0,
        stream>>>(
        kind_w,
        out.w_kind,
        null_seat,
        out.w_seat,
        null_tile,
        out.w_tile_all,
        width,
        out.kind_table,
        out.null_seat_proj,
        out.null_prim
    );
}

}  // namespace

void launch_build_role_table_bf16(
    const __nv_bfloat16* suit,
    const __nv_bfloat16* rank,
    const __nv_bfloat16* honor,
    const __nv_bfloat16* seat,
    const __nv_bfloat16* match,
    __nv_bfloat16* role_out,
    int width,
    cudaStream_t stream
) {
    build_role_table_impl(suit, rank, honor, seat, match, role_out, width, stream);
}

void launch_build_role_table_fp32(
    const float* suit,
    const float* rank,
    const float* honor,
    const float* seat,
    const float* match,
    float* role_out,
    int width,
    cudaStream_t stream
) {
    build_role_table_impl(suit, rank, honor, seat, match, role_out, width, stream);
}

void launch_pack_scorer_weights_bf16(
    const __nv_bfloat16* desc_w0,
    const __nv_bfloat16* kind_w,
    const __nv_bfloat16* null_seat,
    const __nv_bfloat16* null_tile,
    const __nv_bfloat16* edit_w0,
    bool is_edit,
    int width,
    const PackedScorerWeightsBf16& out,
    cudaStream_t stream
) {
    pack_scorer_weights_impl(
        desc_w0,
        kind_w,
        null_seat,
        null_tile,
        edit_w0,
        is_edit,
        width,
        out,
        stream
    );
}

void launch_pack_scorer_weights_fp32(
    const float* desc_w0,
    const float* kind_w,
    const float* null_seat,
    const float* null_tile,
    const float* edit_w0,
    bool is_edit,
    int width,
    const PackedScorerWeightsFp32& out,
    cudaStream_t stream
) {
    pack_scorer_weights_impl(
        desc_w0,
        kind_w,
        null_seat,
        null_tile,
        edit_w0,
        is_edit,
        width,
        out,
        stream
    );
}

void launch_extract_tiles_and_seats_bf16(
    const __nv_bfloat16* encoded,
    __nv_bfloat16* tiles_out,
    __nv_bfloat16* seats_out,
    int batch,
    int width,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    constexpr unsigned int kThreads = 256U;
    if ((width % 8) == 0) {
        const int w_vec = width / 8;
        const std::size_t total =
            static_cast<std::size_t>(batch) * static_cast<std::size_t>(38 * w_vec);
        extract_tiles_and_seats_bf16_vec4_kernel<<<
            static_cast<unsigned int>((total + kThreads - 1U) / kThreads),
            kThreads,
            0,
            stream>>>(encoded, tiles_out, seats_out, batch, w_vec);
        return;
    }
    const std::size_t total =
        static_cast<std::size_t>(batch) * static_cast<std::size_t>(38 * width);
    extract_tiles_and_seats_kernel<<<
        static_cast<unsigned int>((total + kThreads - 1U) / kThreads),
        kThreads,
        0,
        stream>>>(encoded, tiles_out, seats_out, batch, width);
}

namespace detail {

void launch_extract_tiles_fp8_and_seats_bf16_masked(
    const __nv_bfloat16* encoded,
    std::uint8_t* tiles_fp8_out,
    __nv_bfloat16* seats_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int batch,
    int width,
    cudaStream_t stream,
    __nv_bfloat16* global_out,
    const float* actor_weight
) {
    if (batch <= 0 || (width % 8) != 0) {
        return;
    }
    constexpr unsigned int kThreads = 256U;
    const int w_vec = width / 8;
    const int n_toks = (global_out != nullptr) ? kTokenCount : (kTileFaces + kSeatTokens);
    const std::size_t total =
        static_cast<std::size_t>(batch) * static_cast<std::size_t>(n_toks * w_vec);
    extract_tiles_fp8_and_seats_bf16_vec4_kernel<<<
        static_cast<unsigned int>((total + kThreads - 1U) / kThreads),
        kThreads,
        0,
        stream>>>(
        encoded,
        tiles_fp8_out,
        seats_out,
        global_out,
        d_inv_scale,
        d_amax_cur,
        batch,
        w_vec,
        actor_weight
    );
}

}  // namespace detail

void launch_extract_tiles_fp8_and_seats_bf16(
    const __nv_bfloat16* encoded,
    std::uint8_t* tiles_fp8_out,
    __nv_bfloat16* seats_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int batch,
    int width,
    cudaStream_t stream,
    __nv_bfloat16* global_out
) {
    detail::launch_extract_tiles_fp8_and_seats_bf16_masked(
        encoded,
        tiles_fp8_out,
        seats_out,
        d_inv_scale,
        d_amax_cur,
        batch,
        width,
        stream,
        global_out,
        nullptr
    );
}

void launch_extract_tiles_and_seats_fp32(
    const float* encoded,
    float* tiles_out,
    float* seats_out,
    int batch,
    int width,
    cudaStream_t stream
) {
    const std::size_t total =
        static_cast<std::size_t>(batch) * static_cast<std::size_t>(38 * width);
    if (total == 0U) {
        return;
    }
    constexpr unsigned int kThreads = 256U;
    extract_tiles_and_seats_kernel<<<
        static_cast<unsigned int>((total + kThreads - 1U) / kThreads),
        kThreads,
        0,
        stream>>>(encoded, tiles_out, seats_out, batch, width);
}

}  // namespace hydra3::kernels
