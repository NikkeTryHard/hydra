#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <type_traits>

#include "detail/ln_common.cuh"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

using namespace detail;

namespace {

// Single-pass vectorized BF16 gather_pair_ln_bwd for width == 128 (full_w == 256).
template <bool kAddOut>
__global__ __launch_bounds__(128) void gather_pair_ln_bwd_bf16_d128_kernel(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* encoded,
    const __nv_bfloat16* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    __nv_bfloat16* d_encoded,
    float* __restrict__ dgamma_f32,
    float* __restrict__ dbeta_f32,
    int batch,
    int seq_len,
    int idx0,
    int idx1
) {
    constexpr int kRowsPerWarp = 16;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_start = static_cast<int>(blockIdx.x) * (4 * kRowsPerWarp) + warp * kRowsPerWarp;
    const int col = lane * 4;

    const Bf16x4 gl = load_bf16x4(gamma + col);
    const Bf16x4 gr = load_bf16x4(gamma + 128 + col);

    float agl0 = 0.0f, agl1 = 0.0f, agl2 = 0.0f, agl3 = 0.0f;
    float agr0 = 0.0f, agr1 = 0.0f, agr2 = 0.0f, agr3 = 0.0f;
    float abl0 = 0.0f, abl1 = 0.0f, abl2 = 0.0f, abl3 = 0.0f;
    float abr0 = 0.0f, abr1 = 0.0f, abr2 = 0.0f, abr3 = 0.0f;

#pragma unroll 1
    for (int r_off = 0; r_off < kRowsPerWarp; ++r_off) {
        const int b = row_start + r_off;
        if (b >= batch) {
            break;
        }
        const std::size_t base =
            static_cast<std::size_t>(b) * static_cast<std::size_t>(seq_len) * 128U;
        const std::size_t off0 =
            base + static_cast<std::size_t>(idx0) * 128U + static_cast<std::size_t>(col);
        const std::size_t off1 =
            base + static_cast<std::size_t>(idx1) * 128U + static_cast<std::size_t>(col);
        const std::size_t foff = static_cast<std::size_t>(b) * 256U + static_cast<std::size_t>(col);

        const Bf16x4 lv = load_bf16x4(encoded + off0);
        const Bf16x4 rv = load_bf16x4(encoded + off1);
        const Bf16x4 dyl = load_bf16x4(dy + foff);
        const Bf16x4 dyr = load_bf16x4(dy + foff + 128U);
        const float2 l01 = __bfloat1622float2(lv.lo), l23 = __bfloat1622float2(lv.hi);
        const float2 r01 = __bfloat1622float2(rv.lo), r23 = __bfloat1622float2(rv.hi);
        const float2 yl01 = __bfloat1622float2(dyl.lo), yl23 = __bfloat1622float2(dyl.hi);
        const float2 yr01 = __bfloat1622float2(dyr.lo), yr23 = __bfloat1622float2(dyr.hi);

        const float m = mean[b];
        const float rs = rstd[b];
        const float xl0 = (l01.x - m) * rs, xl1 = (l01.y - m) * rs;
        const float xl2 = (l23.x - m) * rs, xl3 = (l23.y - m) * rs;
        const float xr0 = (r01.x - m) * rs, xr1 = (r01.y - m) * rs;
        const float xr2 = (r23.x - m) * rs, xr3 = (r23.y - m) * rs;

        agl0 += yl01.x * xl0;
        agl1 += yl01.y * xl1;
        agl2 += yl23.x * xl2;
        agl3 += yl23.y * xl3;
        agr0 += yr01.x * xr0;
        agr1 += yr01.y * xr1;
        agr2 += yr23.x * xr2;
        agr3 += yr23.y * xr3;
        abl0 += yl01.x;
        abl1 += yl01.y;
        abl2 += yl23.x;
        abl3 += yl23.y;
        abr0 += yr01.x;
        abr1 += yr01.y;
        abr2 += yr23.x;
        abr3 += yr23.y;

        const float2 gl01 = __bfloat1622float2(gl.lo), gl23 = __bfloat1622float2(gl.hi);
        const float2 gr01 = __bfloat1622float2(gr.lo), gr23 = __bfloat1622float2(gr.hi);
        const float dgl0 = yl01.x * gl01.x, dgl1 = yl01.y * gl01.y;
        const float dgl2 = yl23.x * gl23.x, dgl3 = yl23.y * gl23.y;
        const float dgr0 = yr01.x * gr01.x, dgr1 = yr01.y * gr01.y;
        const float dgr2 = yr23.x * gr23.x, dgr3 = yr23.y * gr23.y;

        const float s1 =
            warp_sum(dgl0 + dgl1 + dgl2 + dgl3 + dgr0 + dgr1 + dgr2 + dgr3) * (1.0f / 256.0f);
        const float s2 = warp_sum(
                             dgl0 * xl0 + dgl1 * xl1 + dgl2 * xl2 + dgl3 * xl3 + dgr0 * xr0 +
                             dgr1 * xr1 + dgr2 * xr2 + dgr3 * xr3
                         ) *
            (1.0f / 256.0f);

        float ol0 = rs * (dgl0 - s1 - xl0 * s2);
        float ol1 = rs * (dgl1 - s1 - xl1 * s2);
        float ol2 = rs * (dgl2 - s1 - xl2 * s2);
        float ol3 = rs * (dgl3 - s1 - xl3 * s2);
        float or0 = rs * (dgr0 - s1 - xr0 * s2);
        float or1 = rs * (dgr1 - s1 - xr1 * s2);
        float or2 = rs * (dgr2 - s1 - xr2 * s2);
        float or3 = rs * (dgr3 - s1 - xr3 * s2);
        if constexpr (kAddOut) {
            const Bf16x4 pl = load_bf16x4(d_encoded + off0);
            const Bf16x4 pr = load_bf16x4(d_encoded + off1);
            const float2 pl01 = __bfloat1622float2(pl.lo), pl23 = __bfloat1622float2(pl.hi);
            const float2 pr01 = __bfloat1622float2(pr.lo), pr23 = __bfloat1622float2(pr.hi);
            ol0 += pl01.x;
            ol1 += pl01.y;
            ol2 += pl23.x;
            ol3 += pl23.y;
            or0 += pr01.x;
            or1 += pr01.y;
            or2 += pr23.x;
            or3 += pr23.y;
        }
        store_bf16x4(d_encoded + off0, ol0, ol1, ol2, ol3);
        store_bf16x4(d_encoded + off1, or0, or1, or2, or3);
    }

    __shared__ float sg[4][256];
    __shared__ float sb[4][256];
    sg[warp][col + 0] = agl0;
    sg[warp][col + 1] = agl1;
    sg[warp][col + 2] = agl2;
    sg[warp][col + 3] = agl3;
    sg[warp][128 + col + 0] = agr0;
    sg[warp][128 + col + 1] = agr1;
    sg[warp][128 + col + 2] = agr2;
    sg[warp][128 + col + 3] = agr3;
    sb[warp][col + 0] = abl0;
    sb[warp][col + 1] = abl1;
    sb[warp][col + 2] = abl2;
    sb[warp][col + 3] = abl3;
    sb[warp][128 + col + 0] = abr0;
    sb[warp][128 + col + 1] = abr1;
    sb[warp][128 + col + 2] = abr2;
    sb[warp][128 + col + 3] = abr3;
    __syncthreads();

    const int tid = static_cast<int>(threadIdx.x);
    atomicAdd(&dgamma_f32[tid], sg[0][tid] + sg[1][tid] + sg[2][tid] + sg[3][tid]);
    atomicAdd(&dbeta_f32[tid], sb[0][tid] + sb[1][tid] + sb[2][tid] + sb[3][tid]);
    atomicAdd(
        &dgamma_f32[128 + tid],
        sg[0][128 + tid] + sg[1][128 + tid] + sg[2][128 + tid] + sg[3][128 + tid]
    );
    atomicAdd(
        &dbeta_f32[128 + tid],
        sb[0][128 + tid] + sb[1][128 + tid] + sb[2][128 + tid] + sb[3][128 + tid]
    );
}

template <typename T, bool kAddOut>
__global__ __launch_bounds__(128) void gather_pair_ln_bwd_kernel(
    const T* __restrict__ dy,
    const T* encoded,
    const T* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    T* d_encoded,
    float* __restrict__ dgamma_f32,
    float* __restrict__ dbeta_f32,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width
) {
    constexpr int kRowsPerWarp = 8;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_start = static_cast<int>(blockIdx.x) * (4 * kRowsPerWarp) + warp * kRowsPerWarp;
    const int full_w = 2 * width;
    const float inv_w = 1.0f / static_cast<float>(full_w);

    auto load_f = [](T v) -> float {
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            return __bfloat162float(v);
        } else {
            return v;
        }
    };
    auto store_t = [](float v) -> T {
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            return __float2bfloat16(v);
        } else {
            return v;
        }
    };

    static constexpr int kMaxSmemCols = 1024;
    __shared__ float sg[4][kMaxSmemCols];
    __shared__ float sb[4][kMaxSmemCols];
    const int smem_cols = (full_w < kMaxSmemCols) ? full_w : kMaxSmemCols;
    for (int i = lane; i < smem_cols; i += 32) {
        sg[warp][i] = 0.0f;
        sb[warp][i] = 0.0f;
    }

    for (int r_off = 0; r_off < kRowsPerWarp; ++r_off) {
        const int b = row_start + r_off;
        if (b >= batch) {
            break;
        }
        const std::size_t base = static_cast<std::size_t>(b) * static_cast<std::size_t>(seq_len) *
            static_cast<std::size_t>(width);
        const std::size_t off0 =
            base + static_cast<std::size_t>(idx0) * static_cast<std::size_t>(width);
        const std::size_t off1 =
            base + static_cast<std::size_t>(idx1) * static_cast<std::size_t>(width);
        const std::size_t foff = static_cast<std::size_t>(b) * static_cast<std::size_t>(full_w);
        const float m = mean[b];
        const float rs = rstd[b];
        float s1 = 0.0f;
        float s2 = 0.0f;
        for (int i = lane; i < width; i += 32) {
            const float xh0 = (load_f(encoded[off0 + i]) - m) * rs;
            const float xh1 = (load_f(encoded[off1 + i]) - m) * rs;
            const float y0 = load_f(dy[foff + i]);
            const float y1 = load_f(dy[foff + width + i]);
            const float dg0 = y0 * load_f(gamma[i]);
            const float dg1 = y1 * load_f(gamma[width + i]);
            s1 += dg0 + dg1;
            s2 += dg0 * xh0 + dg1 * xh1;
            if (i < kMaxSmemCols) {
                sg[warp][i] += y0 * xh0;
                sb[warp][i] += y0;
            } else {
                atomicAdd(&dgamma_f32[i], y0 * xh0);
                atomicAdd(&dbeta_f32[i], y0);
            }
            if (width + i < kMaxSmemCols) {
                sg[warp][width + i] += y1 * xh1;
                sb[warp][width + i] += y1;
            } else {
                atomicAdd(&dgamma_f32[width + i], y1 * xh1);
                atomicAdd(&dbeta_f32[width + i], y1);
            }
        }
        s1 = warp_sum(s1) * inv_w;
        s2 = warp_sum(s2) * inv_w;
        for (int i = lane; i < width; i += 32) {
            const float xh0 = (load_f(encoded[off0 + i]) - m) * rs;
            const float xh1 = (load_f(encoded[off1 + i]) - m) * rs;
            const float dg0 = load_f(dy[foff + i]) * load_f(gamma[i]);
            const float dg1 = load_f(dy[foff + width + i]) * load_f(gamma[width + i]);
            float v0 = rs * (dg0 - s1 - xh0 * s2);
            float v1 = rs * (dg1 - s1 - xh1 * s2);
            if constexpr (kAddOut) {
                v0 += load_f(d_encoded[off0 + i]);
                v1 += load_f(d_encoded[off1 + i]);
            }
            d_encoded[off0 + i] = store_t(v0);
            d_encoded[off1 + i] = store_t(v1);
        }
    }
    __syncthreads();
    for (int i = static_cast<int>(threadIdx.x); i < smem_cols; i += static_cast<int>(blockDim.x)) {
        atomicAdd(&dgamma_f32[i], sg[0][i] + sg[1][i] + sg[2][i] + sg[3][i]);
        atomicAdd(&dbeta_f32[i], sb[0][i] + sb[1][i] + sb[2][i] + sb[3][i]);
    }
}

// Vectorized multi-CTA BF16 role_table_bwd for width == 128: grid = (39, batch_tiles),
// 128 threads = 8 half-warps reading uint4 (8 BF16s/lane) across batch tiles.
__global__ __launch_bounds__(128) void role_table_bwd_bf16_d128_kernel(
    const __nv_bfloat16* __restrict__ d_x_pre,
    float* __restrict__ d_suit,
    float* __restrict__ d_rank,
    float* __restrict__ d_honor,
    float* __restrict__ d_seat,
    float* __restrict__ d_match,
    int batch,
    int batch_tiles
) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= 39) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;  // 0..7
    const int hlane = tid & 15;
    const int col = hlane * 8;
    const int tile = static_cast<int>(blockIdx.y);
    const int b_per_tile = (batch + batch_tiles - 1) / batch_tiles;
    const int b0 = tile * b_per_tile;
    const int b1 = (b0 + b_per_tile < batch) ? (b0 + b_per_tile) : batch;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int b = b0 + hw; b < b1; b += 8) {
        const std::size_t off =
            (static_cast<std::size_t>(b) * 39U + static_cast<std::size_t>(tok)) * 128U +
            static_cast<std::size_t>(col);
        const Bf16x8 v = load_bf16x8(d_x_pre + off);
        const float2 f01 = __bfloat1622float2(v.v0);
        const float2 f23 = __bfloat1622float2(v.v1);
        const float2 f45 = __bfloat1622float2(v.v2);
        const float2 f67 = __bfloat1622float2(v.v3);
        a0 += f01.x;
        a1 += f01.y;
        a2 += f23.x;
        a3 += f23.y;
        a4 += f45.x;
        a5 += f45.y;
        a6 += f67.x;
        a7 += f67.y;
    }

    auto fold_hw = [](float v) {
        return v + __shfl_xor_sync(kFullMask, v, 16);
    };
    a0 = fold_hw(a0);
    a1 = fold_hw(a1);
    a2 = fold_hw(a2);
    a3 = fold_hw(a3);
    a4 = fold_hw(a4);
    a5 = fold_hw(a5);
    a6 = fold_hw(a6);
    a7 = fold_hw(a7);

    __shared__ float sa[4][128];
    const int warp = tid >> 5;
    if ((tid & 16) == 0) {
        sa[warp][col + 0] = a0;
        sa[warp][col + 1] = a1;
        sa[warp][col + 2] = a2;
        sa[warp][col + 3] = a3;
        sa[warp][col + 4] = a4;
        sa[warp][col + 5] = a5;
        sa[warp][col + 6] = a6;
        sa[warp][col + 7] = a7;
    }
    __syncthreads();

    const float tot = sa[0][tid] + sa[1][tid] + sa[2][tid] + sa[3][tid];
    if (tok < 27) {
        const int s = tok / 9;
        const int r = tok - s * 9;
        atomicAdd(&d_suit[s * 128 + tid], tot);
        atomicAdd(&d_rank[r * 128 + tid], tot);
    } else if (tok < 34) {
        atomicAdd(&d_honor[(tok - 27) * 128 + tid], tot);
    } else if (tok < 38) {
        atomicAdd(&d_seat[(tok - 34) * 128 + tid], tot);
    } else {
        atomicAdd(&d_match[tid], tot);
    }
}

// Reduce d_x_pre[B, 39, D] over the batch into the suit [3, D], rank [9, D],
// honor [7, D], seat [4, D], and match [D] gradients. The grid has 39 blocks and
// each block has D threads.
template <typename T>
__global__ __launch_bounds__(256) void role_table_bwd_kernel(
    const T* __restrict__ d_x_pre,
    float* __restrict__ d_suit,
    float* __restrict__ d_rank,
    float* __restrict__ d_honor,
    float* __restrict__ d_seat,
    float* __restrict__ d_match,
    int batch,
    int width
) {
    const int tok = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (tok >= 39 || col >= width) {
        return;
    }
    float acc = 0.0f;
    for (int b = 0; b < batch; ++b) {
        const std::size_t idx =
            (static_cast<std::size_t>(b) * 39U + static_cast<std::size_t>(tok)) *
                static_cast<std::size_t>(width) +
            static_cast<std::size_t>(col);
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            acc += __bfloat162float(d_x_pre[idx]);
        } else {
            acc += d_x_pre[idx];
        }
    }
    if (tok < 27) {
        const int s = tok / 9;
        const int r = tok - s * 9;
        atomicAdd(&d_suit[s * width + col], acc);
        atomicAdd(&d_rank[r * width + col], acc);
    } else if (tok < 34) {
        atomicAdd(&d_honor[(tok - 27) * width + col], acc);
    } else if (tok < 38) {
        atomicAdd(&d_seat[(tok - 34) * width + col], acc);
    } else {
        atomicAdd(&d_match[col], acc);
    }
}

}  // namespace

void launch_gather_pair_ln_bwd_bf16(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* encoded,
    const __nv_bfloat16* gamma,
    const float* mean,
    const float* rstd,
    __nv_bfloat16* d_encoded,
    float* dgamma_f32,
    float* dbeta_f32,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width,
    bool add_to_d_encoded,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    if (width == 128) {
        const unsigned int blocks = (static_cast<unsigned int>(batch) + 63U) / 64U;
        if (add_to_d_encoded) {
            gather_pair_ln_bwd_bf16_d128_kernel<true><<<blocks, 128, 0, stream>>>(
                dy,
                encoded,
                gamma,
                mean,
                rstd,
                d_encoded,
                dgamma_f32,
                dbeta_f32,
                batch,
                seq_len,
                idx0,
                idx1
            );
        } else {
            gather_pair_ln_bwd_bf16_d128_kernel<false><<<blocks, 128, 0, stream>>>(
                dy,
                encoded,
                gamma,
                mean,
                rstd,
                d_encoded,
                dgamma_f32,
                dbeta_f32,
                batch,
                seq_len,
                idx0,
                idx1
            );
        }
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(batch) + 31U) / 32U;
    if (add_to_d_encoded) {
        gather_pair_ln_bwd_kernel<__nv_bfloat16, true><<<blocks, 128, 0, stream>>>(
            dy,
            encoded,
            gamma,
            mean,
            rstd,
            d_encoded,
            dgamma_f32,
            dbeta_f32,
            batch,
            seq_len,
            idx0,
            idx1,
            width
        );
    } else {
        gather_pair_ln_bwd_kernel<__nv_bfloat16, false><<<blocks, 128, 0, stream>>>(
            dy,
            encoded,
            gamma,
            mean,
            rstd,
            d_encoded,
            dgamma_f32,
            dbeta_f32,
            batch,
            seq_len,
            idx0,
            idx1,
            width
        );
    }
}

void launch_gather_pair_ln_bwd_fp32(
    const float* dy,
    const float* encoded,
    const float* gamma,
    const float* mean,
    const float* rstd,
    float* d_encoded,
    float* dgamma_f32,
    float* dbeta_f32,
    int batch,
    int seq_len,
    int idx0,
    int idx1,
    int width,
    bool add_to_d_encoded,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(batch) + 31U) / 32U;
    if (add_to_d_encoded) {
        gather_pair_ln_bwd_kernel<float, true><<<blocks, 128, 0, stream>>>(
            dy,
            encoded,
            gamma,
            mean,
            rstd,
            d_encoded,
            dgamma_f32,
            dbeta_f32,
            batch,
            seq_len,
            idx0,
            idx1,
            width
        );
    } else {
        gather_pair_ln_bwd_kernel<float, false><<<blocks, 128, 0, stream>>>(
            dy,
            encoded,
            gamma,
            mean,
            rstd,
            d_encoded,
            dgamma_f32,
            dbeta_f32,
            batch,
            seq_len,
            idx0,
            idx1,
            width
        );
    }
}

void launch_role_table_bwd_bf16(
    const __nv_bfloat16* d_x_pre,
    float* d_suit,
    float* d_rank,
    float* d_honor,
    float* d_seat,
    float* d_match,
    int batch,
    int width,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    if (width == 128) {
        const int batch_tiles = (batch >= 256) ? 4 : 1;
        const dim3 grid(39U, static_cast<unsigned int>(batch_tiles));
        role_table_bwd_bf16_d128_kernel<<<grid, 128U, 0, stream>>>(
            d_x_pre,
            d_suit,
            d_rank,
            d_honor,
            d_seat,
            d_match,
            batch,
            batch_tiles
        );
        return;
    }
    const dim3 grid(39U, (static_cast<unsigned int>(width) + 255U) / 256U);
    const unsigned int threads = (width > 256) ? 256U : static_cast<unsigned int>(width);
    role_table_bwd_kernel<__nv_bfloat16><<<grid, threads, 0, stream>>>(
        d_x_pre,
        d_suit,
        d_rank,
        d_honor,
        d_seat,
        d_match,
        batch,
        width
    );
}

void launch_role_table_bwd_fp32(
    const float* d_x_pre,
    float* d_suit,
    float* d_rank,
    float* d_honor,
    float* d_seat,
    float* d_match,
    int batch,
    int width,
    cudaStream_t stream
) {
    if (batch <= 0) {
        return;
    }
    const dim3 grid(39U, (static_cast<unsigned int>(width) + 255U) / 256U);
    const unsigned int threads = (width > 256) ? 256U : static_cast<unsigned int>(width);
    role_table_bwd_kernel<float><<<grid, threads, 0, stream>>>(
        d_x_pre,
        d_suit,
        d_rank,
        d_honor,
        d_seat,
        d_match,
        batch,
        width
    );
}

}  // namespace hydra3::kernels
