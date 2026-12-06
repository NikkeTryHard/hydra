#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "detail/scorer_common.cuh"
#include "hydra3/config.hpp"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

using detail::from_f32;
using detail::to_f32;

// Scatter d_tiles[B, 34, D], d_seats[B, 4, D], and d_global_in[B, 2, D] into
// d_encoded[B, 39, D], moving 16 bytes per uint4. The index math needs no integer
// division when D is a multiple of 8.
template <bool kOverwrite>
__global__ void __launch_bounds__(128) scatter_scorer_d_encoded_bf16_vec4_kernel(
    const __nv_bfloat16* __restrict__ d_tiles,
    const __nv_bfloat16* __restrict__ d_seats,
    const __nv_bfloat16* __restrict__ d_global_in,
    __nv_bfloat16* __restrict__ d_encoded,
    int batch,
    int width_vec
) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch) {
        return;
    }
    const auto* dt_v = reinterpret_cast<const uint4*>(d_tiles) +
        static_cast<std::size_t>(b) * static_cast<std::size_t>(kTileFaces) *
            static_cast<std::size_t>(width_vec);
    const auto* ds_v = reinterpret_cast<const uint4*>(d_seats) +
        static_cast<std::size_t>(b) * static_cast<std::size_t>(kSeatTokens) *
            static_cast<std::size_t>(width_vec);
    const auto* dg_v = reinterpret_cast<const uint4*>(d_global_in) +
        static_cast<std::size_t>(b) * 2U * static_cast<std::size_t>(width_vec);
    auto* de_v = reinterpret_cast<uint4*>(d_encoded) +
        static_cast<std::size_t>(b) * static_cast<std::size_t>(kTokenCount) *
            static_cast<std::size_t>(width_vec);

    auto add_u4_bf16 = [](uint4 a, uint4 b_in) -> uint4 {
        auto add2 = [](unsigned int x, unsigned int y) -> unsigned int {
            const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x));
            const float2 fy = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&y));
            const __nv_bfloat162 res = __floats2bfloat162_rn(fx.x + fy.x, fx.y + fy.y);
            return *reinterpret_cast<const unsigned int*>(&res);
        };
        return make_uint4(
            add2(a.x, b_in.x),
            add2(a.y, b_in.y),
            add2(a.z, b_in.z),
            add2(a.w, b_in.w)
        );
    };

    const int total_vecs = kTokenCount * width_vec;
    for (int i = static_cast<int>(threadIdx.x); i < total_vecs; i += static_cast<int>(blockDim.x)) {
        const int tok = i / width_vec;
        const int c = i - tok * width_vec;
        if (tok < kTileFaces) {
            de_v[i] = dt_v[i];
        } else if (tok == kSelfSeatToken) {
            if constexpr (kOverwrite) {
                de_v[i] = add_u4_bf16(ds_v[c], dg_v[width_vec + c]);
            } else {
                de_v[i] = add_u4_bf16(add_u4_bf16(de_v[i], ds_v[c]), dg_v[width_vec + c]);
            }
        } else if (tok < kMatchToken) {
            de_v[i] = ds_v[(tok - kTileFaces) * width_vec + c];
        } else {
            if constexpr (kOverwrite) {
                de_v[i] = dg_v[c];
            } else {
                de_v[i] = add_u4_bf16(de_v[i], dg_v[c]);
            }
        }
    }
}

// Scatter d_tiles[B, 34, D], d_seats[B, 4, D], and d_global_in[B, 2, D] back into
// d_encoded[B, 39, D]. Tokens 34 (self seat) and 38 (match) add onto the critic
// gradient already in d_encoded; all other tokens, 0..33 and 35..37, overwrite
// directly, which avoids a cudaMemset on d_encoded.
template <typename T>
__global__ void scatter_scorer_d_encoded_kernel(
    const T* __restrict__ d_tiles,
    const T* __restrict__ d_seats,
    const T* __restrict__ d_global_in,
    T* __restrict__ d_encoded,
    int batch,
    int width
) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t row_stride =
        static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(width);
    const std::size_t total = static_cast<std::size_t>(batch) * row_stride;
    if (idx >= total) {
        return;
    }
    const std::size_t b = idx / row_stride;
    const std::size_t rem = idx - b * row_stride;
    const std::size_t tok = rem / static_cast<std::size_t>(width);
    const std::size_t col = rem - tok * static_cast<std::size_t>(width);
    const auto W = static_cast<std::size_t>(width);

    if (tok < static_cast<std::size_t>(kTileFaces)) {
        d_encoded[idx] = d_tiles[(b * static_cast<std::size_t>(kTileFaces) + tok) * W + col];
    } else if (tok == static_cast<std::size_t>(kSelfSeatToken)) {
        const float v = to_f32(d_encoded[idx]) +
            to_f32(d_seats[(b * static_cast<std::size_t>(kSeatTokens) + 0U) * W + col]) +
            to_f32(d_global_in[(b * 2U + 1U) * W + col]);
        d_encoded[idx] = from_f32<T>(v);
    } else if (tok < static_cast<std::size_t>(kMatchToken)) {
        const std::size_t s = tok - static_cast<std::size_t>(kTileFaces);
        d_encoded[idx] = d_seats[(b * static_cast<std::size_t>(kSeatTokens) + s) * W + col];
    } else {
        const float v = to_f32(d_encoded[idx]) + to_f32(d_global_in[(b * 2U + 0U) * W + col]);
        d_encoded[idx] = from_f32<T>(v);
    }
}

// Backpropagate through the small scorer projections:
// d_kind_w comes from d_kind_table times w_kind,
// d_null_seat comes from d_null_seat_proj times w_seat, and
// d_null_tile comes from d_null_prim times w_prim.
__global__ void backprop_small_scorer_tables_kernel(
    const float* __restrict__ d_kind_table,
    const float* __restrict__ desc_w0_f32,
    const float* __restrict__ d_null_seat_proj,
    const float* __restrict__ d_null_prim,
    float* __restrict__ grad_kind_w,
    float* __restrict__ grad_null_seat,
    float* __restrict__ grad_null_tile,
    int width
) {
    const int job = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(threadIdx.x);
    if (col >= width) {
        return;
    }
    const int desc_stride = 6 * width + 14;
    const float* d_vec = nullptr;
    int block_col_off = 0;
    float* dst = nullptr;
    if (job < kActionKindCount) {
        d_vec = d_kind_table + static_cast<std::size_t>(job) * static_cast<std::size_t>(width);
        block_col_off = 0 * width;  // w_kind
        dst = grad_kind_w + static_cast<std::size_t>(job) * static_cast<std::size_t>(width) + col;
    } else if (job == kActionKindCount) {
        d_vec = d_null_seat_proj;
        block_col_off = 1 * width;  // w_seat
        dst = grad_null_seat + col;
    } else {
        d_vec = d_null_prim;
        block_col_off = 2 * width;  // w_prim
        dst = grad_null_tile + col;
    }
    float acc = 0.0f;
    for (int r = 0; r < width; ++r) {
        acc += d_vec[r] *
            desc_w0_f32
                [static_cast<std::size_t>(r) * static_cast<std::size_t>(desc_stride) +
                 static_cast<std::size_t>(block_col_off + col)];
    }
    *dst += acc;
}

// Unpack the factored dW into the gradients for desc.proj.0.weight and
// edit.0.weight and edit.0.bias, adding the outer-product contributions from
// d_kind_table, d_null_seat_proj, and d_null_prim.
__global__ void unpack_scorer_w0_grads_kernel(
    PackedScorerGradsF32 g,
    const float* __restrict__ kind_w,
    const float* __restrict__ null_seat,
    const float* __restrict__ null_tile,
    float* __restrict__ grad_desc_w0,
    float* __restrict__ grad_edit_w0,
    float* __restrict__ grad_edit_b0,
    bool is_edit,
    int width
) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = width * width;
    if (idx >= total) {
        return;
    }
    const int row = idx / width;
    const int col = idx - row * width;
    const int desc_stride = 6 * width + 14;
    float* drow =
        grad_desc_w0 + static_cast<std::size_t>(row) * static_cast<std::size_t>(desc_stride);

    float d_wk = 0.0f;
    for (int k = 0; k < kActionKindCount; ++k) {
        d_wk += g.d_kind_table[k * width + row] * kind_w[k * width + col];
    }
    drow[0 * width + col] += d_wk;
    drow[1 * width + col] += g.d_w_seat[idx] + g.d_null_seat_proj[row] * null_seat[col];
    drow[2 * width + col] += g.d_w_tile_all[idx] + g.d_null_prim[row] * null_tile[col];
    drow[3 * width + col] += g.d_w_tile_all[total + idx];
    drow[4 * width + col] += g.d_w_global[row * (2 * width) + col];
    drow[5 * width + col] += g.d_w_global[row * (2 * width) + width + col];

    if (col < 14) {
        drow[6 * width + col] += g.d_w_scal_t[col * width + row];
    }
    if (is_edit && grad_edit_w0 != nullptr) {
        const int edit_stride = width + 2;
        const std::size_t eb =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(edit_stride);
        grad_edit_w0[eb + static_cast<std::size_t>(col)] += g.d_w_tile_all[2 * total + idx];
        if (col == 0) {
            grad_edit_w0[eb + static_cast<std::size_t>(width)] +=
                g.d_w_count[row] * (1.0f / static_cast<float>(kMaxOwnCount));
            grad_edit_w0[eb + static_cast<std::size_t>(width + 1)] += g.d_w_red[row];
            if (grad_edit_b0 != nullptr) {
                grad_edit_b0[row] += g.d_b_edit[row];
            }
        }
    }
}

}  // namespace

void launch_scatter_scorer_d_encoded_bf16(
    const __nv_bfloat16* d_tiles,
    const __nv_bfloat16* d_seats,
    const __nv_bfloat16* d_global_in,
    __nv_bfloat16* d_encoded,
    int batch,
    int width,
    cudaStream_t stream,
    bool overwrite_d_encoded
) {
    if (batch <= 0 || width <= 0) {
        return;
    }
    if ((width & 7) == 0) {
        if (overwrite_d_encoded) {
            scatter_scorer_d_encoded_bf16_vec4_kernel<true>
                <<<static_cast<unsigned int>(batch), 128U, 0, stream>>>(
                    d_tiles,
                    d_seats,
                    d_global_in,
                    d_encoded,
                    batch,
                    width / 8
                );
        } else {
            scatter_scorer_d_encoded_bf16_vec4_kernel<false>
                <<<static_cast<unsigned int>(batch), 128U, 0, stream>>>(
                    d_tiles,
                    d_seats,
                    d_global_in,
                    d_encoded,
                    batch,
                    width / 8
                );
        }
        return;
    }
    if (overwrite_d_encoded) {
        (void)cudaMemsetAsync(
            d_encoded,
            0,
            static_cast<std::size_t>(batch) * static_cast<std::size_t>(kTokenCount) *
                static_cast<std::size_t>(width) * sizeof(__nv_bfloat16),
            stream
        );
    }
    const std::size_t total = static_cast<std::size_t>(batch) *
        static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(width);
    constexpr unsigned int kThreads = 256U;
    scatter_scorer_d_encoded_kernel<__nv_bfloat16>
        <<<static_cast<unsigned int>((total + kThreads - 1U) / kThreads), kThreads, 0, stream>>>(
            d_tiles,
            d_seats,
            d_global_in,
            d_encoded,
            batch,
            width
        );
}

void launch_scatter_scorer_d_encoded_fp32(
    const float* d_tiles,
    const float* d_seats,
    const float* d_global_in,
    float* d_encoded,
    int batch,
    int width,
    cudaStream_t stream
) {
    const std::size_t total = static_cast<std::size_t>(batch) *
        static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(width);
    if (total == 0U) {
        return;
    }
    constexpr unsigned int kThreads = 256U;
    scatter_scorer_d_encoded_kernel<float>
        <<<static_cast<unsigned int>((total + kThreads - 1U) / kThreads), kThreads, 0, stream>>>(
            d_tiles,
            d_seats,
            d_global_in,
            d_encoded,
            batch,
            width
        );
}

void launch_unpack_scorer_grads_f32(
    const PackedScorerGradsF32& g,
    const float* desc_w0_f32,
    const float* kind_w_f32,
    const float* null_seat_f32,
    const float* null_tile_f32,
    float* grad_desc_w0,
    float* grad_kind_w,
    float* grad_null_seat,
    float* grad_null_tile,
    float* grad_edit_w0,
    float* grad_edit_b0,
    bool is_edit,
    int width,
    cudaStream_t stream
) {
    backprop_small_scorer_tables_kernel<<<
        kActionKindCount + 2,
        static_cast<unsigned int>(width),
        0,
        stream>>>(
        g.d_kind_table,
        desc_w0_f32,
        g.d_null_seat_proj,
        g.d_null_prim,
        grad_kind_w,
        grad_null_seat,
        grad_null_tile,
        width
    );
    const int total = width * width;
    constexpr unsigned int kThreads = 256U;
    unpack_scorer_w0_grads_kernel<<<
        static_cast<unsigned int>((total + 255) / 256),
        kThreads,
        0,
        stream>>>(
        g,
        kind_w_f32,
        null_seat_f32,
        null_tile_f32,
        grad_desc_w0,
        grad_edit_w0,
        grad_edit_b0,
        is_edit,
        width
    );
}

}  // namespace hydra3::kernels
