#include "hydra3/kernels.cuh"

#include "hydra3/config.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace hydra3::kernels {

namespace {

__device__ __forceinline__ float to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float to_f32(float x) { return x; }

template <typename T>
__device__ __forceinline__ T from_f32(float x);

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) {
    return __float2bfloat16(x);
}

template <>
__device__ __forceinline__ float from_f32<float>(float x) {
    return x;
}

template <typename T>
__device__ __forceinline__ float gelu_for(float x) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        const float inner = kSqrt2OverPi * x * (1.0f + 0.044715f * x * x);
        const float e = __expf(fminf(fmaxf(2.0f * inner, -30.0f), 30.0f));
        return 0.5f * x * (1.0f + (e - 1.0f) * __frcp_rn(e + 1.0f));
    } else {
        return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
    }
}

template <typename T>
__device__ __forceinline__ float dgelu_for(float x) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kCoeff = 0.044715f;
        const float x2 = x * x;
        const float inner = kSqrt2OverPi * x * (1.0f + kCoeff * x2);
        const float e = __expf(fminf(fmaxf(2.0f * inner, -30.0f), 30.0f));
        const float th = (e - 1.0f) * __frcp_rn(e + 1.0f);
        const float sech2 = 1.0f - th * th;
        return 0.5f * (1.0f + th + x * sech2 * kSqrt2OverPi * (1.0f + 3.0f * kCoeff * x2));
    } else {
        constexpr float kInvSqrt2 = 0.7071067811865475244f;
        constexpr float kInvSqrt2Pi = 0.39894228040143267794f;
        return 0.5f * (1.0f + erff(x * kInvSqrt2)) + x * kInvSqrt2Pi * expf(-0.5f * x * x);
    }
}

template <typename T>
__global__ void build_role_table_kernel(const T *__restrict__ suit, const T *__restrict__ rank,
                                        const T *__restrict__ honor, const T *__restrict__ seat,
                                        const T *__restrict__ match, T *__restrict__ out,
                                        int width) {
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
__global__ void pack_scorer_weights_kernel(const T *__restrict__ desc_w0,
                                           const T *__restrict__ edit_w0, bool is_edit, int width,
                                           T *__restrict__ w_tile_all, T *__restrict__ w_seat,
                                           T *__restrict__ w_global, T *__restrict__ w_kind,
                                           T *__restrict__ w_scal_t, T *__restrict__ w_count,
                                           T *__restrict__ w_red) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = width * width;
    const int desc_stride = 6 * width + 14;
    if (idx < total) {
        const int row = idx / width;
        const int col = idx - row * width;
        const T *drow = desc_w0 + static_cast<std::size_t>(row) * static_cast<std::size_t>(desc_stride);
        w_kind[idx] = drow[0 * width + col];
        w_seat[idx] = drow[1 * width + col];
        w_tile_all[idx] = drow[2 * width + col];                         // w_prim
        w_tile_all[total + idx] = drow[3 * width + col];                 // w_rem
        w_global[row * (2 * width) + col] = drow[4 * width + col];       // w_match
        w_global[row * (2 * width) + width + col] = drow[5 * width + col]; // w_actor
        if (is_edit && edit_w0 != nullptr) {
            const int edit_stride = width + 2;
            w_tile_all[2 * total + idx] =
                    edit_w0[static_cast<std::size_t>(row) * static_cast<std::size_t>(edit_stride) +
                            static_cast<std::size_t>(col)];
        }
        if (col < 14) {
            w_scal_t[col * width + row] = drow[6 * width + col];
        }
        if (col == 0 && is_edit && edit_w0 != nullptr) {
            const int edit_stride = width + 2;
            const std::size_t eb =
                    static_cast<std::size_t>(row) * static_cast<std::size_t>(edit_stride);
            w_count[row] = from_f32<T>(to_f32(edit_w0[eb + static_cast<std::size_t>(width)]) *
                                       (1.0f / static_cast<float>(kMaxOwnCount)));
            w_red[row] = edit_w0[eb + static_cast<std::size_t>(width + 1)];
        }
    }
}

// Compute kind_table[13, D] = kind_w @ w_kind^T, null_seat_proj[D] = null_seat @ w_seat^T,
// null_prim[D] = null_tile @ w_prim^T. Grid = 15 blocks (0..12=kind, 13=null_seat, 14=null_prim),
// blockDim = D (128).
template <typename T>
__global__ void project_small_scorer_tables_kernel(
        const T *__restrict__ kind_w, const T *__restrict__ w_kind,
        const T *__restrict__ null_seat, const T *__restrict__ w_seat,
        const T *__restrict__ null_tile, const T *__restrict__ w_prim, int width,
        T *__restrict__ kind_table, T *__restrict__ null_seat_proj, T *__restrict__ null_prim) {
    const int job = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(threadIdx.x);
    if (row >= width) {
        return;
    }
    const T *vec = nullptr;
    const T *w_row = nullptr;
    T *dst = nullptr;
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
__global__ void extract_tiles_and_seats_kernel(const T *__restrict__ encoded,
                                               T *__restrict__ tiles_out,
                                               T *__restrict__ seats_out, int batch, int width) {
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
    const T val = encoded[(b * static_cast<std::size_t>(kTokenCount) + tok) *
                                  static_cast<std::size_t>(width) +
                          col];
    if (tok < static_cast<std::size_t>(kTileFaces)) {
        tiles_out[(b * static_cast<std::size_t>(kTileFaces) + tok) *
                          static_cast<std::size_t>(width) +
                  col] = val;
    } else {
        seats_out[(b * static_cast<std::size_t>(kSeatTokens) +
                   (tok - static_cast<std::size_t>(kTileFaces))) *
                          static_cast<std::size_t>(width) +
                  col] = val;
    }
}

// 16-byte uint4 vectorized extraction for BF16 when width is a multiple of 8.
__global__ void extract_tiles_and_seats_bf16_vec4_kernel(const __nv_bfloat16 *__restrict__ encoded,
                                                         __nv_bfloat16 *__restrict__ tiles_out,
                                                         __nv_bfloat16 *__restrict__ seats_out,
                                                         int batch, int width_vec) {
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
    const auto *enc_v = reinterpret_cast<const uint4 *>(encoded);
    const uint4 val = enc_v[(b * static_cast<std::size_t>(kTokenCount) + tok) *
                                    static_cast<std::size_t>(width_vec) +
                            col];
    if (tok < static_cast<std::size_t>(kTileFaces)) {
        reinterpret_cast<uint4 *>(tiles_out)[(b * static_cast<std::size_t>(kTileFaces) + tok) *
                                                     static_cast<std::size_t>(width_vec) +
                                             col] = val;
    } else {
        reinterpret_cast<uint4 *>(seats_out)[(b * static_cast<std::size_t>(kSeatTokens) +
                                              (tok - static_cast<std::size_t>(kTileFaces))) *
                                                     static_cast<std::size_t>(width_vec) +
                                             col] = val;
    }
}

// Fused ragged descriptor + sparse unique-first private edit forward pass.
// One CTA per decision b (grid=(B,), block=(D,)).
// Matches model_descriptor.py + model_scorer.py algebraically:
//   - Absent primary -> null_prim; absent source -> null_seat_proj.
//   - Absent removal slots -> 0.0f (NEVER null_tile!).
//   - Duplicate removal faces are merged into one unique before/after state pair.
//   - edit[2] is factored outside the before/after GELU difference.
template <typename T, bool kIsEdit>
__global__ void __launch_bounds__(256) fused_desc_edit_fwd_kernel(
        const std::int8_t *__restrict__ desc_i8, const std::uint32_t *__restrict__ offsets,
        const std::uint8_t *__restrict__ legal_count, const T *__restrict__ tokens,
        const T *__restrict__ kind_table, const T *__restrict__ seat_proj,
        const T *__restrict__ null_seat_proj, const T *__restrict__ tile_all,
        const T *__restrict__ null_prim, const T *__restrict__ global_term,
        const T *__restrict__ w_scal_t, const T *__restrict__ w_count, const T *__restrict__ w_red,
        const T *__restrict__ b_edit, T *__restrict__ desc_pre_out,
        T *__restrict__ desc_hidden_out, T *__restrict__ delta_hidden_out, int width) {
    const int b = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(threadIdx.x);
    const int lc = static_cast<int>(legal_count[b]);
    if (lc <= 0) {
        return;
    }
    const std::uint32_t row_off = offsets[b];

    __shared__ float s_own_cnt[kTileFaces];
    __shared__ float s_own_red[kTileFaces];
    __shared__ std::int8_t s_desc[kActionWidth];

    if constexpr (kIsEdit) {
        if (col < kTileFaces) {
            const std::size_t tok_base =
                    (static_cast<std::size_t>(b) * static_cast<std::size_t>(kTokenCount) +
                     static_cast<std::size_t>(col)) *
                    static_cast<std::size_t>(kTokenWidth);
            s_own_cnt[col] = fminf(fmaxf(to_f32(tokens[tok_base + 0U]), 0.0f),
                                   static_cast<float>(kMaxOwnCount));
            s_own_red[col] = fminf(fmaxf(to_f32(tokens[tok_base + 1U]), 0.0f), 1.0f);
        }
    }

    const float g_val = to_f32(global_term[static_cast<std::size_t>(b) *
                                                   static_cast<std::size_t>(width) +
                                           static_cast<std::size_t>(col)]);
    const float ns_val = to_f32(null_seat_proj[col]);
    const float np_val = to_f32(null_prim[col]);
    const float wc_val = kIsEdit ? to_f32(w_count[col]) : 0.0f;
    const float wr_val = kIsEdit ? to_f32(w_red[col]) : 0.0f;
    const float be_val = kIsEdit ? to_f32(b_edit[col]) : 0.0f;

    const int tile_cols = kIsEdit ? (3 * width) : (2 * width);
    const T *tile_b = tile_all + static_cast<std::size_t>(b) *
                                         static_cast<std::size_t>(kTileFaces) *
                                         static_cast<std::size_t>(tile_cols);
    const T *seat_b = seat_proj + static_cast<std::size_t>(b) *
                                          static_cast<std::size_t>(kSeatTokens) *
                                          static_cast<std::size_t>(width);

    for (int k = 0; k < lc; ++k) {
        const std::size_t r = static_cast<std::size_t>(row_off) + static_cast<std::size_t>(k);
        if (col < kActionWidth) {
            s_desc[col] = desc_i8[r * static_cast<std::size_t>(kActionWidth) +
                                  static_cast<std::size_t>(col)];
        }
        __syncthreads();

        // Sanitize all descriptor fields identically to model_action.py:48-89.
        int kind = static_cast<int>(s_desc[1]);
        if (kind < 0) {
            kind = 0;
        } else if (kind >= kActionKindCount) {
            kind = kActionKindCount - 1;
        }
        const int src_raw = static_cast<int>(s_desc[2]);
        const bool src_ok = (src_raw >= 0 && src_raw < kSeatTokens);
        const int pri_raw = static_cast<int>(s_desc[3]);
        const bool pri_ok = (pri_raw >= 0 && pri_raw < kTileFaces);
        const bool pri_red = pri_ok && (s_desc[4] > 0);
        const bool drawn = (s_desc[5] > 0);
        const bool riichi = (s_desc[6] > 0);
        const bool claim = (s_desc[15] > 0);

        int rem[4];
        bool rem_ok[4];
        int rem_red[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int rr = static_cast<int>(s_desc[7 + j]);
            rem_ok[j] = (rr >= 0 && rr < kTileFaces);
            rem[j] = rem_ok[j] ? rr : 0;
            rem_red[j] = (rem_ok[j] && s_desc[11 + j] > 0) ? 1 : 0;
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
                const float ac = fminf(fmaxf(bc - static_cast<float>(rem_cnt), 0.0f),
                                       static_cast<float>(kMaxOwnCount));
                const float ar = fminf(fmaxf(br - static_cast<float>(rem_red_sum), 0.0f), 1.0f);
                const float base = to_f32(tile_b[f * tile_cols + 2 * width + col]) + be_val;
                const float after_pre = base + ac * wc_val + ar * wr_val;
                const float before_pre = base + bc * wc_val + br * wr_val;
                d_edit += gelu_for<T>(after_pre) - gelu_for<T>(before_pre);
            }
            delta_hidden_out[out_idx] = from_f32<T>(d_edit);
        }
        __syncthreads();
    }
}

// =============================================================================
// Phase 3 Backward Kernels: Fused Descriptor + Sparse Edit, Scatter, Unpack
// =============================================================================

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
        const std::int8_t *__restrict__ desc_i8, const std::uint32_t *__restrict__ offsets,
        const std::uint8_t *__restrict__ legal_count, const T *__restrict__ tokens,
        const T *__restrict__ tile_all, const T *__restrict__ w_count, const T *__restrict__ w_red,
        const T *__restrict__ b_edit, const T *__restrict__ desc_pre,
        const T *__restrict__ d_desc_hidden, const T *__restrict__ d_delta_hidden,
        T *__restrict__ d_tile_all, T *__restrict__ d_seat_proj, T *__restrict__ d_global_term,
        PackedScorerGradsF32 shared_grads, int width) {
    const int b = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(threadIdx.x);
    const int tile_cols = kIsEdit ? (3 * width) : (2 * width);

    T *d_tile_b = d_tile_all + static_cast<std::size_t>(b) *
                                       static_cast<std::size_t>(kTileFaces) *
                                       static_cast<std::size_t>(tile_cols);
    T *d_seat_b = d_seat_proj + static_cast<std::size_t>(b) *
                                        static_cast<std::size_t>(kSeatTokens) *
                                        static_cast<std::size_t>(width);
    T *d_glob_b = d_global_term +
                  static_cast<std::size_t>(b) * static_cast<std::size_t>(width);

    // Block-exclusive zero-init of d_tile_all[b] (no atomics needed anywhere on d_tile_b!).
    const T zero_t = from_f32<T>(0.0f);
    for (int f = 0; f < kTileFaces; ++f) {
        d_tile_b[f * tile_cols + col] = zero_t;
        d_tile_b[f * tile_cols + width + col] = zero_t;
        if constexpr (kIsEdit) {
            d_tile_b[f * tile_cols + 2 * width + col] = zero_t;
        }
    }

    const int lc = static_cast<int>(legal_count[b]);
    if (lc <= 0) {
        for (int s = 0; s < kSeatTokens; ++s) {
            d_seat_b[s * width + col] = zero_t;
        }
        d_glob_b[col] = zero_t;
        return;
    }

    __shared__ float s_own_cnt[kTileFaces];
    __shared__ float s_own_red[kTileFaces];
    __shared__ std::int8_t s_desc[kActionWidth];
    __shared__ float s_shg[32][128]; // 16 KiB: CTA-local FP32 accumulator for D == 128

    const bool use_smem_acc = (width <= 128);
    if (use_smem_acc) {
#pragma unroll
        for (int s = 0; s < 32; ++s) {
            s_shg[s][col] = 0.0f;
        }
    }

    if constexpr (kIsEdit) {
        if (col < kTileFaces) {
            const std::size_t tok_base =
                    (static_cast<std::size_t>(b) * static_cast<std::size_t>(kTokenCount) +
                     static_cast<std::size_t>(col)) *
                    static_cast<std::size_t>(kTokenWidth);
            s_own_cnt[col] = fminf(fmaxf(to_f32(tokens[tok_base + 0U]), 0.0f),
                                   static_cast<float>(kMaxOwnCount));
            s_own_red[col] = fminf(fmaxf(to_f32(tokens[tok_base + 1U]), 0.0f), 1.0f);
        }
    }

    const float wc_val = kIsEdit ? to_f32(w_count[col]) : 0.0f;
    const float wr_val = kIsEdit ? to_f32(w_red[col]) : 0.0f;
    const float be_val = kIsEdit ? to_f32(b_edit[col]) : 0.0f;
    const T *tile_b = tile_all + static_cast<std::size_t>(b) *
                                         static_cast<std::size_t>(kTileFaces) *
                                         static_cast<std::size_t>(tile_cols);

    float acc_glob = 0.0f;
    float acc_seat0 = 0.0f;
    float acc_seat1 = 0.0f;
    float acc_seat2 = 0.0f;
    float acc_seat3 = 0.0f;
    const std::uint32_t row_off = offsets[b];

    auto add_shared = [&](int slot, float *direct_ptr, float val) {
        if (use_smem_acc) {
            s_shg[slot][col] += val;
        } else {
            atomicAdd(direct_ptr, val);
        }
    };

    for (int k = 0; k < lc; ++k) {
        const std::size_t r = static_cast<std::size_t>(row_off) + static_cast<std::size_t>(k);
        if (col < kActionWidth) {
            s_desc[col] = desc_i8[r * static_cast<std::size_t>(kActionWidth) +
                                  static_cast<std::size_t>(col)];
        }
        __syncthreads();

        int kind = static_cast<int>(s_desc[1]);
        if (kind < 0) {
            kind = 0;
        } else if (kind >= kActionKindCount) {
            kind = kActionKindCount - 1;
        }
        const int src_raw = static_cast<int>(s_desc[2]);
        const bool src_ok = (src_raw >= 0 && src_raw < kSeatTokens);
        const int pri_raw = static_cast<int>(s_desc[3]);
        const bool pri_ok = (pri_raw >= 0 && pri_raw < kTileFaces);
        const bool pri_red = pri_ok && (s_desc[4] > 0);
        const bool drawn = (s_desc[5] > 0);
        const bool riichi = (s_desc[6] > 0);
        const bool claim = (s_desc[15] > 0);

        int rem[4];
        bool rem_ok[4];
        int rem_red[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int rr = static_cast<int>(s_desc[7 + j]);
            rem_ok[j] = (rr >= 0 && rr < kTileFaces);
            rem[j] = rem_ok[j] ? rr : 0;
            rem_red[j] = (rem_ok[j] && s_desc[11 + j] > 0) ? 1 : 0;
        }

        const std::size_t r_idx =
                r * static_cast<std::size_t>(width) + static_cast<std::size_t>(col);
        // 1. Public descriptor backward: g_acc = d_desc_hidden * dgelu(desc_pre)
        const float g_acc = to_f32(d_desc_hidden[r_idx]) * dgelu_for<T>(to_f32(desc_pre[r_idx]));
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
                add_shared(15 + 6 + j, shared_grads.d_w_scal_t + (6 + j) * width + col, g_acc);
            }
            if (rem_red[j] != 0) {
                add_shared(15 + 10 + j, shared_grads.d_w_scal_t + (10 + j) * width + col, g_acc);
            }
        }

        // 2. Sparse unique-first private edit backward:
        if constexpr (kIsEdit) {
            const float g_dh = to_f32(d_delta_hidden[r_idx]);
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
                const float ac = fminf(fmaxf(bc - static_cast<float>(rem_cnt), 0.0f),
                                       static_cast<float>(kMaxOwnCount));
                const float ar = fminf(fmaxf(br - static_cast<float>(rem_red_sum), 0.0f), 1.0f);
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
        __syncthreads();
    }

    // Flush block-exclusive d_seat_b and d_glob_b once.
    d_seat_b[0 * width + col] = from_f32<T>(acc_seat0);
    d_seat_b[1 * width + col] = from_f32<T>(acc_seat1);
    d_seat_b[2 * width + col] = from_f32<T>(acc_seat2);
    d_seat_b[3 * width + col] = from_f32<T>(acc_seat3);
    d_glob_b[col] = from_f32<T>(acc_glob);

    // Flush CTA-accumulated shared gradients via direct fast FP32 atomicAdd (1 per non-zero slot!).
    if (use_smem_acc) {
        for (int k = 0; k < kActionKindCount; ++k) {
            const float v = s_shg[k][col];
            if (v != 0.0f) {
                atomicAdd(shared_grads.d_kind_table + k * width + col, v);
            }
        }
        if (s_shg[13][col] != 0.0f) {
            atomicAdd(shared_grads.d_null_seat_proj + col, s_shg[13][col]);
        }
        if (s_shg[14][col] != 0.0f) {
            atomicAdd(shared_grads.d_null_prim + col, s_shg[14][col]);
        }
        for (int s = 0; s < 14; ++s) {
            const float v = s_shg[15 + s][col];
            if (v != 0.0f) {
                atomicAdd(shared_grads.d_w_scal_t + s * width + col, v);
            }
        }
        if constexpr (kIsEdit) {
            if (s_shg[29][col] != 0.0f) {
                atomicAdd(shared_grads.d_w_count + col, s_shg[29][col]);
            }
            if (s_shg[30][col] != 0.0f) {
                atomicAdd(shared_grads.d_w_red + col, s_shg[30][col]);
            }
            if (s_shg[31][col] != 0.0f) {
                atomicAdd(shared_grads.d_b_edit + col, s_shg[31][col]);
            }
        }
    }
}

// Vectorized 16B uint4 scatter of d_tiles[B,34,D] + d_seats[B,4,D] + d_global_in[B,2,D]
// into d_encoded[B,39,D] (zero integer divisions when D % 8 == 0!).
__global__ void __launch_bounds__(128) scatter_scorer_d_encoded_bf16_vec4_kernel(
        const __nv_bfloat16 *__restrict__ d_tiles, const __nv_bfloat16 *__restrict__ d_seats,
        const __nv_bfloat16 *__restrict__ d_global_in, __nv_bfloat16 *__restrict__ d_encoded,
        int batch, int width_vec) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch) {
        return;
    }
    const auto *dt_v = reinterpret_cast<const uint4 *>(d_tiles) +
                       static_cast<std::size_t>(b) * static_cast<std::size_t>(kTileFaces) *
                               static_cast<std::size_t>(width_vec);
    const auto *ds_v = reinterpret_cast<const uint4 *>(d_seats) +
                       static_cast<std::size_t>(b) * static_cast<std::size_t>(kSeatTokens) *
                               static_cast<std::size_t>(width_vec);
    const auto *dg_v = reinterpret_cast<const uint4 *>(d_global_in) +
                       static_cast<std::size_t>(b) * 2U * static_cast<std::size_t>(width_vec);
    auto *de_v = reinterpret_cast<uint4 *>(d_encoded) +
                 static_cast<std::size_t>(b) * static_cast<std::size_t>(kTokenCount) *
                         static_cast<std::size_t>(width_vec);

    auto add_u4_bf16 = [](uint4 a, uint4 b_in) -> uint4 {
        auto add2 = [](unsigned int x, unsigned int y) -> unsigned int {
            const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x));
            const float2 fy = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&y));
            const __nv_bfloat162 res = __floats2bfloat162_rn(fx.x + fy.x, fx.y + fy.y);
            return *reinterpret_cast<const unsigned int *>(&res);
        };
        return make_uint4(add2(a.x, b_in.x), add2(a.y, b_in.y), add2(a.z, b_in.z),
                          add2(a.w, b_in.w));
    };

    const int total_vecs = kTokenCount * width_vec;
    for (int i = static_cast<int>(threadIdx.x); i < total_vecs; i += static_cast<int>(blockDim.x)) {
        const int tok = i / width_vec;
        const int c = i - tok * width_vec;
        if (tok < kTileFaces) {
            de_v[i] = dt_v[i];
        } else if (tok == kSelfSeatToken) {
            de_v[i] = add_u4_bf16(add_u4_bf16(de_v[i], ds_v[c]), dg_v[width_vec + c]);
        } else if (tok < kMatchToken) {
            de_v[i] = ds_v[(tok - kTileFaces) * width_vec + c];
        } else {
            de_v[i] = add_u4_bf16(de_v[i], dg_v[c]);
        }
    }
}

// Scatter d_tiles[B,34,D] + d_seats[B,4,D] + d_global_in[B,2,D] back into d_encoded[B,39,D].
// Tokens 34 (self seat) and 38 (match) ADD onto critic's gradient already in d_encoded;
// all other tokens 0..33 and 35..37 overwrite directly (avoiding cudaMemset on d_encoded!).
template <typename T>
__global__ void scatter_scorer_d_encoded_kernel(const T *__restrict__ d_tiles,
                                                const T *__restrict__ d_seats,
                                                const T *__restrict__ d_global_in,
                                                T *__restrict__ d_encoded, int batch, int width) {
    const std::size_t idx =
            static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
            static_cast<std::size_t>(threadIdx.x);
    const std::size_t row_stride = static_cast<std::size_t>(kTokenCount) * static_cast<std::size_t>(width);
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

// Backprop small scorer projections:
//   kind_table = kind_w @ w_kind^T  -> d_kind_w = d_kind_table @ w_kind
//   null_seat_proj = null_seat @ w_seat^T -> d_null_seat = d_null_seat_proj @ w_seat
//   null_prim = null_tile @ w_prim^T -> d_null_tile = d_null_prim @ w_prim
__global__ void backprop_small_scorer_tables_kernel(
        const float *__restrict__ d_kind_table, const float *__restrict__ desc_w0_f32,
        const float *__restrict__ d_null_seat_proj, const float *__restrict__ d_null_prim,
        float *__restrict__ grad_kind_w, float *__restrict__ grad_null_seat,
        float *__restrict__ grad_null_tile, int width) {
    const int job = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(threadIdx.x);
    if (col >= width) {
        return;
    }
    const int desc_stride = 6 * width + 14;
    const float *d_vec = nullptr;
    int block_col_off = 0;
    float *dst = nullptr;
    if (job < kActionKindCount) {
        d_vec = d_kind_table + static_cast<std::size_t>(job) * static_cast<std::size_t>(width);
        block_col_off = 0 * width; // w_kind
        dst = grad_kind_w + static_cast<std::size_t>(job) * static_cast<std::size_t>(width) + col;
    } else if (job == kActionKindCount) {
        d_vec = d_null_seat_proj;
        block_col_off = 1 * width; // w_seat
        dst = grad_null_seat + col;
    } else {
        d_vec = d_null_prim;
        block_col_off = 2 * width; // w_prim
        dst = grad_null_tile + col;
    }
    float acc = 0.0f;
    for (int r = 0; r < width; ++r) {
        acc += d_vec[r] *
               desc_w0_f32[static_cast<std::size_t>(r) * static_cast<std::size_t>(desc_stride) +
                           static_cast<std::size_t>(block_col_off + col)];
    }
    *dst += acc;
}

// Unpack factored dW into grad[desc.proj.0.weight] and grad[edit.0.weight/bias],
// adding the outer-product contributions from d_kind_table, d_null_seat_proj, d_null_prim.
__global__ void unpack_scorer_w0_grads_kernel(
        PackedScorerGradsF32 g, const float *__restrict__ kind_w,
        const float *__restrict__ null_seat, const float *__restrict__ null_tile,
        float *__restrict__ grad_desc_w0, float *__restrict__ grad_edit_w0,
        float *__restrict__ grad_edit_b0, bool is_edit, int width) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = width * width;
    if (idx >= total) {
        return;
    }
    const int row = idx / width;
    const int col = idx - row * width;
    const int desc_stride = 6 * width + 14;
    float *drow =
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

} // namespace

void launch_build_role_table_bf16(const __nv_bfloat16 *suit, const __nv_bfloat16 *rank,
                                  const __nv_bfloat16 *honor, const __nv_bfloat16 *seat,
                                  const __nv_bfloat16 *match, __nv_bfloat16 *role_out, int width,
                                  cudaStream_t stream) {
    const int total = kTokenCount * width;
    constexpr unsigned int kThreads = 256U;
    build_role_table_kernel<<<static_cast<unsigned int>((total + 255) / 256), kThreads, 0,
                              stream>>>(suit, rank, honor, seat, match, role_out, width);
}

void launch_build_role_table_fp32(const float *suit, const float *rank, const float *honor,
                                  const float *seat, const float *match, float *role_out, int width,
                                  cudaStream_t stream) {
    const int total = kTokenCount * width;
    constexpr unsigned int kThreads = 256U;
    build_role_table_kernel<<<static_cast<unsigned int>((total + 255) / 256), kThreads, 0,
                              stream>>>(suit, rank, honor, seat, match, role_out, width);
}

void launch_pack_scorer_weights_bf16(const __nv_bfloat16 *desc_w0, const __nv_bfloat16 *kind_w,
                                     const __nv_bfloat16 *null_seat, const __nv_bfloat16 *null_tile,
                                     const __nv_bfloat16 *edit_w0, bool is_edit, int width,
                                     const PackedScorerWeightsBf16 &out, cudaStream_t stream) {
    const int total = width * width;
    constexpr unsigned int kThreads = 256U;
    pack_scorer_weights_kernel<<<static_cast<unsigned int>((total + 255) / 256), kThreads, 0,
                                 stream>>>(desc_w0, edit_w0, is_edit, width, out.w_tile_all,
                                           out.w_seat, out.w_global, out.w_kind, out.w_scal_t,
                                           out.w_count, out.w_red);
    project_small_scorer_tables_kernel<<<kActionKindCount + 2, static_cast<unsigned int>(width), 0,
                                         stream>>>(kind_w, out.w_kind, null_seat, out.w_seat,
                                                   null_tile, out.w_tile_all, width, out.kind_table,
                                                   out.null_seat_proj, out.null_prim);
}

void launch_pack_scorer_weights_fp32(const float *desc_w0, const float *kind_w,
                                     const float *null_seat, const float *null_tile,
                                     const float *edit_w0, bool is_edit, int width,
                                     const PackedScorerWeightsFp32 &out, cudaStream_t stream) {
    const int total = width * width;
    constexpr unsigned int kThreads = 256U;
    pack_scorer_weights_kernel<<<static_cast<unsigned int>((total + 255) / 256), kThreads, 0,
                                 stream>>>(desc_w0, edit_w0, is_edit, width, out.w_tile_all,
                                           out.w_seat, out.w_global, out.w_kind, out.w_scal_t,
                                           out.w_count, out.w_red);
    project_small_scorer_tables_kernel<<<kActionKindCount + 2, static_cast<unsigned int>(width), 0,
                                         stream>>>(kind_w, out.w_kind, null_seat, out.w_seat,
                                                   null_tile, out.w_tile_all, width, out.kind_table,
                                                   out.null_seat_proj, out.null_prim);
}

void launch_extract_tiles_and_seats_bf16(const __nv_bfloat16 *encoded, __nv_bfloat16 *tiles_out,
                                         __nv_bfloat16 *seats_out, int batch, int width,
                                         cudaStream_t stream) {
    if (batch <= 0) {
        return;
    }
    constexpr unsigned int kThreads = 256U;
    if ((width % 8) == 0) {
        const int w_vec = width / 8;
        const std::size_t total =
                static_cast<std::size_t>(batch) * static_cast<std::size_t>(38 * w_vec);
        extract_tiles_and_seats_bf16_vec4_kernel<<<
                static_cast<unsigned int>((total + kThreads - 1U) / kThreads), kThreads, 0,
                stream>>>(encoded, tiles_out, seats_out, batch, w_vec);
        return;
    }
    const std::size_t total =
            static_cast<std::size_t>(batch) * static_cast<std::size_t>(38 * width);
    extract_tiles_and_seats_kernel<<<static_cast<unsigned int>((total + kThreads - 1U) / kThreads),
                                     kThreads, 0, stream>>>(encoded, tiles_out, seats_out, batch,
                                                            width);
}

void launch_extract_tiles_and_seats_fp32(const float *encoded, float *tiles_out, float *seats_out,
                                         int batch, int width, cudaStream_t stream) {
    const std::size_t total =
            static_cast<std::size_t>(batch) * static_cast<std::size_t>(38 * width);
    if (total == 0U) {
        return;
    }
    constexpr unsigned int kThreads = 256U;
    extract_tiles_and_seats_kernel<<<static_cast<unsigned int>((total + kThreads - 1U) / kThreads),
                                     kThreads, 0, stream>>>(encoded, tiles_out, seats_out, batch,
                                                            width);
}

void launch_fused_desc_edit_fwd_bf16(
        const std::int8_t *desc_i8, const std::uint32_t *offsets, const std::uint8_t *legal_count,
        const __nv_bfloat16 *tokens_bf16, const __nv_bfloat16 *kind_table,
        const __nv_bfloat16 *seat_proj, const __nv_bfloat16 *null_seat_proj,
        const __nv_bfloat16 *tile_all, const __nv_bfloat16 *null_prim,
        const __nv_bfloat16 *global_term, const __nv_bfloat16 *w_scal_t,
        const __nv_bfloat16 *w_count, const __nv_bfloat16 *w_red, const __nv_bfloat16 *b_edit,
        __nv_bfloat16 *desc_pre_out, __nv_bfloat16 *desc_hidden_out,
        __nv_bfloat16 *delta_hidden_out, bool is_edit, int batch, int width, cudaStream_t stream) {
    if (batch <= 0) {
        return;
    }
    if (is_edit) {
        fused_desc_edit_fwd_kernel<__nv_bfloat16, true>
                <<<static_cast<unsigned int>(batch), static_cast<unsigned int>(width), 0, stream>>>(
                        desc_i8, offsets, legal_count, tokens_bf16, kind_table, seat_proj,
                        null_seat_proj, tile_all, null_prim, global_term, w_scal_t, w_count, w_red,
                        b_edit, desc_pre_out, desc_hidden_out, delta_hidden_out, width);
    } else {
        fused_desc_edit_fwd_kernel<__nv_bfloat16, false>
                <<<static_cast<unsigned int>(batch), static_cast<unsigned int>(width), 0, stream>>>(
                        desc_i8, offsets, legal_count, tokens_bf16, kind_table, seat_proj,
                        null_seat_proj, tile_all, null_prim, global_term, w_scal_t, nullptr,
                        nullptr, nullptr, desc_pre_out, desc_hidden_out, nullptr, width);
    }
}

void launch_fused_desc_edit_fwd_fp32(
        const std::int8_t *desc_i8, const std::uint32_t *offsets, const std::uint8_t *legal_count,
        const float *tokens_fp32, const float *kind_table, const float *seat_proj,
        const float *null_seat_proj, const float *tile_all, const float *null_prim,
        const float *global_term, const float *w_scal_t, const float *w_count, const float *w_red,
        const float *b_edit, float *desc_pre_out, float *desc_hidden_out, float *delta_hidden_out,
        bool is_edit, int batch, int width, cudaStream_t stream) {
    if (batch <= 0) {
        return;
    }
    if (is_edit) {
        fused_desc_edit_fwd_kernel<float, true>
                <<<static_cast<unsigned int>(batch), static_cast<unsigned int>(width), 0, stream>>>(
                        desc_i8, offsets, legal_count, tokens_fp32, kind_table, seat_proj,
                        null_seat_proj, tile_all, null_prim, global_term, w_scal_t, w_count, w_red,
                        b_edit, desc_pre_out, desc_hidden_out, delta_hidden_out, width);
    } else {
        fused_desc_edit_fwd_kernel<float, false>
                <<<static_cast<unsigned int>(batch), static_cast<unsigned int>(width), 0, stream>>>(
                        desc_i8, offsets, legal_count, tokens_fp32, kind_table, seat_proj,
                        null_seat_proj, tile_all, null_prim, global_term, w_scal_t, nullptr,
                        nullptr, nullptr, desc_pre_out, desc_hidden_out, nullptr, width);
    }
}

void launch_fused_desc_edit_bwd_bf16(
        const std::int8_t *desc_i8, const std::uint32_t *offsets, const std::uint8_t *legal_count,
        const __nv_bfloat16 *tokens_bf16, const __nv_bfloat16 *tile_all,
        const __nv_bfloat16 *w_count, const __nv_bfloat16 *w_red, const __nv_bfloat16 *b_edit,
        const __nv_bfloat16 *desc_pre, const __nv_bfloat16 *d_desc_hidden,
        const __nv_bfloat16 *d_delta_hidden, __nv_bfloat16 *d_tile_all, __nv_bfloat16 *d_seat_proj,
        __nv_bfloat16 *d_global_term, const PackedScorerGradsF32 &shared_grads, bool is_edit,
        int batch, int width, cudaStream_t stream) {
    if (batch <= 0) {
        return;
    }
    if (is_edit) {
        fused_desc_edit_bwd_kernel<__nv_bfloat16, true>
                <<<static_cast<unsigned int>(batch), static_cast<unsigned int>(width), 0, stream>>>(
                        desc_i8, offsets, legal_count, tokens_bf16, tile_all, w_count, w_red,
                        b_edit, desc_pre, d_desc_hidden, d_delta_hidden, d_tile_all, d_seat_proj,
                        d_global_term, shared_grads, width);
    } else {
        fused_desc_edit_bwd_kernel<__nv_bfloat16, false>
                <<<static_cast<unsigned int>(batch), static_cast<unsigned int>(width), 0, stream>>>(
                        desc_i8, offsets, legal_count, tokens_bf16, tile_all, nullptr, nullptr,
                        nullptr, desc_pre, d_desc_hidden, nullptr, d_tile_all, d_seat_proj,
                        d_global_term, shared_grads, width);
    }
}

void launch_fused_desc_edit_bwd_fp32(
        const std::int8_t *desc_i8, const std::uint32_t *offsets, const std::uint8_t *legal_count,
        const float *tokens_fp32, const float *tile_all, const float *w_count, const float *w_red,
        const float *b_edit, const float *desc_pre, const float *d_desc_hidden,
        const float *d_delta_hidden, float *d_tile_all, float *d_seat_proj, float *d_global_term,
        const PackedScorerGradsF32 &shared_grads, bool is_edit, int batch, int width,
        cudaStream_t stream) {
    if (batch <= 0) {
        return;
    }
    if (is_edit) {
        fused_desc_edit_bwd_kernel<float, true>
                <<<static_cast<unsigned int>(batch), static_cast<unsigned int>(width), 0, stream>>>(
                        desc_i8, offsets, legal_count, tokens_fp32, tile_all, w_count, w_red,
                        b_edit, desc_pre, d_desc_hidden, d_delta_hidden, d_tile_all, d_seat_proj,
                        d_global_term, shared_grads, width);
    } else {
        fused_desc_edit_bwd_kernel<float, false>
                <<<static_cast<unsigned int>(batch), static_cast<unsigned int>(width), 0, stream>>>(
                        desc_i8, offsets, legal_count, tokens_fp32, tile_all, nullptr, nullptr,
                        nullptr, desc_pre, d_desc_hidden, nullptr, d_tile_all, d_seat_proj,
                        d_global_term, shared_grads, width);
    }
}

void launch_scatter_scorer_d_encoded_bf16(const __nv_bfloat16 *d_tiles,
                                          const __nv_bfloat16 *d_seats,
                                          const __nv_bfloat16 *d_global_in,
                                          __nv_bfloat16 *d_encoded, int batch, int width,
                                          cudaStream_t stream) {
    if (batch <= 0 || width <= 0) {
        return;
    }
    if ((width & 7) == 0) {
        scatter_scorer_d_encoded_bf16_vec4_kernel<<<static_cast<unsigned int>(batch), 128U, 0,
                                                    stream>>>(d_tiles, d_seats, d_global_in,
                                                              d_encoded, batch, width / 8);
        return;
    }
    const std::size_t total = static_cast<std::size_t>(batch) *
                              static_cast<std::size_t>(kTokenCount) *
                              static_cast<std::size_t>(width);
    constexpr unsigned int kThreads = 256U;
    scatter_scorer_d_encoded_kernel<__nv_bfloat16>
            <<<static_cast<unsigned int>((total + kThreads - 1U) / kThreads), kThreads, 0,
               stream>>>(d_tiles, d_seats, d_global_in, d_encoded, batch, width);
}

void launch_scatter_scorer_d_encoded_fp32(const float *d_tiles, const float *d_seats,
                                          const float *d_global_in, float *d_encoded, int batch,
                                          int width, cudaStream_t stream) {
    const std::size_t total = static_cast<std::size_t>(batch) *
                              static_cast<std::size_t>(kTokenCount) *
                              static_cast<std::size_t>(width);
    if (total == 0U) {
        return;
    }
    constexpr unsigned int kThreads = 256U;
    scatter_scorer_d_encoded_kernel<float>
            <<<static_cast<unsigned int>((total + kThreads - 1U) / kThreads), kThreads, 0,
               stream>>>(d_tiles, d_seats, d_global_in, d_encoded, batch, width);
}

void launch_unpack_scorer_grads_f32(
        const PackedScorerGradsF32 &g, const float *desc_w0_f32, const float *kind_w_f32,
        const float *null_seat_f32, const float *null_tile_f32, float *grad_desc_w0,
        float *grad_kind_w, float *grad_null_seat, float *grad_null_tile, float *grad_edit_w0,
        float *grad_edit_b0, bool is_edit, int width, cudaStream_t stream) {
    backprop_small_scorer_tables_kernel<<<kActionKindCount + 2, static_cast<unsigned int>(width), 0,
                                          stream>>>(g.d_kind_table, desc_w0_f32, g.d_null_seat_proj,
                                                    g.d_null_prim, grad_kind_w, grad_null_seat,
                                                    grad_null_tile, width);
    const int total = width * width;
    constexpr unsigned int kThreads = 256U;
    unpack_scorer_w0_grads_kernel<<<static_cast<unsigned int>((total + 255) / 256), kThreads, 0,
                                    stream>>>(g, kind_w_f32, null_seat_f32, null_tile_f32,
                                              grad_desc_w0, grad_edit_w0, grad_edit_b0, is_edit,
                                              width);
}

} // namespace hydra3::kernels
