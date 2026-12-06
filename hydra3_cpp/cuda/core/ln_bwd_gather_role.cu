#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <type_traits>

#include "detail/ln_common.cuh"
#include "detail/v7_common.cuh"
#include "hydra3/g4_profile.hpp"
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
    auto unpack4 = [](Bf16x4 b, float (&o)[4]) {
        const float2 f0 = __bfloat1622float2(b.lo), f1 = __bfloat1622float2(b.hi);
        o[0] = f0.x;
        o[1] = f0.y;
        o[2] = f1.x;
        o[3] = f1.y;
    };
    float glf[4], grf[4];
    unpack4(load_bf16x4(gamma + col), glf);
    unpack4(load_bf16x4(gamma + 128 + col), grf);
    float agl[4]{}, agr[4]{}, abl[4]{}, abr[4]{};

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

        float lf[4], rf[4], ylf[4], yrf[4];
        unpack4(load_bf16x4(encoded + off0), lf);
        unpack4(load_bf16x4(encoded + off1), rf);
        unpack4(load_bf16x4(dy + foff), ylf);
        unpack4(load_bf16x4(dy + foff + 128U), yrf);

        const float m = mean[b], rs = rstd[b];
        float xl[4], xr[4], dgl[4], dgr[4];
        float s1 = 0.0f, s2 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            xl[j] = (lf[j] - m) * rs;
            xr[j] = (rf[j] - m) * rs;
            agl[j] += ylf[j] * xl[j];
            agr[j] += yrf[j] * xr[j];
            abl[j] += ylf[j];
            abr[j] += yrf[j];
            dgl[j] = ylf[j] * glf[j];
            dgr[j] = yrf[j] * grf[j];
            s1 += dgl[j] + dgr[j];
            s2 += dgl[j] * xl[j] + dgr[j] * xr[j];
        }
        s1 = warp_sum(s1) * (1.0f / 256.0f);
        s2 = warp_sum(s2) * (1.0f / 256.0f);

        float ol[4], orv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ol[j] = rs * (dgl[j] - s1 - xl[j] * s2);
            orv[j] = rs * (dgr[j] - s1 - xr[j] * s2);
        }
        if constexpr (kAddOut) {
            float pl[4], pr[4];
            unpack4(load_bf16x4(d_encoded + off0), pl);
            unpack4(load_bf16x4(d_encoded + off1), pr);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                ol[j] += pl[j];
                orv[j] += pr[j];
            }
        }
        store_bf16x4(d_encoded + off0, ol[0], ol[1], ol[2], ol[3]);
        store_bf16x4(d_encoded + off1, orv[0], orv[1], orv[2], orv[3]);
    }

    __shared__ float sg[4][256];
    __shared__ float sb[4][256];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sg[warp][col + j] = agl[j];
        sg[warp][128 + col + j] = agr[j];
        sb[warp][col + j] = abl[j];
        sb[warp][128 + col + j] = abr[j];
    }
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

template <typename T, bool kGather, bool kAddOut>
__global__ __launch_bounds__(128) void pair_ln_bwd_generic_kernel(
    const T* __restrict__ dy,
    const T* src0,
    const T* src1,
    const T* __restrict__ gamma,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    T* dst0,
    T* dst1,
    float* __restrict__ dgamma_f32,
    float* __restrict__ dbeta_f32,
    int rows,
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

    static constexpr int kMaxSmemCols = 1024;
    __shared__ float sg[4][kMaxSmemCols];
    __shared__ float sb[4][kMaxSmemCols];
    const int smem_cols = (full_w < kMaxSmemCols) ? full_w : kMaxSmemCols;
    for (int i = lane; i < smem_cols; i += 32) {
        sg[warp][i] = 0.0f;
        sb[warp][i] = 0.0f;
    }

    const T* s1_base = kGather ? src0 : src1;
    T* d1_base = kGather ? dst0 : dst1;
    for (int r_off = 0; r_off < kRowsPerWarp; ++r_off) {
        const int b = row_start + r_off;
        if (b >= rows) {
            break;
        }
        std::size_t off0 = 0U, off1 = 0U;
        if constexpr (kGather) {
            const std::size_t base = static_cast<std::size_t>(b) *
                static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(width);
            off0 = base + static_cast<std::size_t>(idx0) * static_cast<std::size_t>(width);
            off1 = base + static_cast<std::size_t>(idx1) * static_cast<std::size_t>(width);
        } else {
            off0 = static_cast<std::size_t>(b) * static_cast<std::size_t>(width);
            off1 = off0;
        }
        const std::size_t foff = static_cast<std::size_t>(b) * static_cast<std::size_t>(full_w);
        const float m = mean[b], rs = rstd[b];
        float s1 = 0.0f, s2 = 0.0f;
        for (int i = lane; i < width; i += 32) {
            const float xh0 = (load_elem_f32(src0[off0 + i]) - m) * rs;
            const float xh1 = (load_elem_f32(s1_base[off1 + i]) - m) * rs;
            const float y0 = load_elem_f32(dy[foff + i]);
            const float y1 = load_elem_f32(dy[foff + width + i]);
            const float dg0 = y0 * load_elem_f32(gamma[i]);
            const float dg1 = y1 * load_elem_f32(gamma[width + i]);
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
            const float xh0 = (load_elem_f32(src0[off0 + i]) - m) * rs;
            const float xh1 = (load_elem_f32(s1_base[off1 + i]) - m) * rs;
            const float dg0 = load_elem_f32(dy[foff + i]) * load_elem_f32(gamma[i]);
            const float dg1 = load_elem_f32(dy[foff + width + i]) * load_elem_f32(gamma[width + i]);
            float v0 = rs * (dg0 - s1 - xh0 * s2);
            float v1 = rs * (dg1 - s1 - xh1 * s2);
            if constexpr (kAddOut) {
                v0 += load_elem_f32(dst0[off0 + i]);
                v1 += load_elem_f32(d1_base[off1 + i]);
            }
            dst0[off0 + i] = store_elem_t<T>(v0);
            d1_base[off1 + i] = store_elem_t<T>(v1);
        }
    }
    __syncthreads();
    for (int i = static_cast<int>(threadIdx.x); i < smem_cols; i += static_cast<int>(blockDim.x)) {
        atomicAdd(&dgamma_f32[i], sg[0][i] + sg[1][i] + sg[2][i] + sg[3][i]);
        atomicAdd(&dbeta_f32[i], sb[0][i] + sb[1][i] + sb[2][i] + sb[3][i]);
    }
}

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
    const int hw = tid >> 4, hlane = tid & 15, col = hlane * 8;
    const int tile = static_cast<int>(blockIdx.y);
    const int b_per_tile = (batch + batch_tiles - 1) / batch_tiles;
    const int b0 = tile * b_per_tile;
    const int b1 = (b0 + b_per_tile < batch) ? (b0 + b_per_tile) : batch;

    float a[8]{};
    for (int b = b0 + hw; b < b1; b += 8) {
        const std::size_t off =
            (static_cast<std::size_t>(b) * 39U + static_cast<std::size_t>(tok)) * 128U +
            static_cast<std::size_t>(col);
        fma8_from_bf16(
            load_bf16x8(d_x_pre + off),
            1.0f,
            a[0],
            a[1],
            a[2],
            a[3],
            a[4],
            a[5],
            a[6],
            a[7]
        );
    }
    __shared__ float sa[4][128];
    const int warp = tid >> 5;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        a[j] += __shfl_xor_sync(kFullMask, a[j], 16);
        if ((tid & 16) == 0) {
            sa[warp][col + j] = a[j];
        }
    }
    __syncthreads();

    const float tot = sa[0][tid] + sa[1][tid] + sa[2][tid] + sa[3][tid];
    if (tok < 27) {
        const int s = tok / 9;
        atomicAdd(&d_suit[s * 128 + tid], tot);
        atomicAdd(&d_rank[(tok - s * 9) * 128 + tid], tot);
    } else if (tok < 34) {
        atomicAdd(&d_honor[(tok - 27) * 128 + tid], tot);
    } else if (tok < 38) {
        atomicAdd(&d_seat[(tok - 34) * 128 + tid], tot);
    } else {
        atomicAdd(&d_match[tid], tot);
    }
}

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
        acc += load_elem_f32(d_x_pre[idx]);
    }
    if (tok < 27) {
        const int s = tok / 9;
        atomicAdd(&d_suit[s * width + col], acc);
        atomicAdd(&d_rank[(tok - s * 9) * width + col], acc);
    } else if (tok < 34) {
        atomicAdd(&d_honor[(tok - 27) * width + col], acc);
    } else if (tok < 38) {
        atomicAdd(&d_seat[(tok - 34) * width + col], acc);
    } else {
        atomicAdd(&d_match[col], acc);
    }
}

struct PairLnBwd512Args {
    const __nv_bfloat16* dy;
    const __nv_bfloat16* src0;
    const __nv_bfloat16* src1;
    const __nv_bfloat16* gamma;
    const float* mean;
    const float* rstd;
    __nv_bfloat16* dst0;
    __nv_bfloat16* dst1;
    float* dgamma_f32;
    float* dbeta_f32;
    float* d_right_bias_grad_f32;
    int rows;
    int seq_len;
    int idx0;
    int idx1;
};

template <bool kEnabled>
struct SmemRightBias512 {
    float buf[16U][32U];
};

template <>
struct SmemRightBias512<false> {
    float dummy;
};

template <bool kGather, bool kAddOut, bool kAccRightBias>
__global__ __launch_bounds__(128, 5) void pair_ln_bwd_bf16_w512_kernel(PairLnBwd512Args a) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = lane * 16;

    __shared__ std::uint32_t s_gamma[2U][8U][32U];
    __shared__ float s_dg[32U][32U];
    __shared__ float s_db[32U][32U];
    __shared__ SmemRightBias512<kAccRightBias> s_rb;

    if (warp < 2) {
        const __nv_bfloat16* gp = a.gamma + static_cast<std::size_t>(warp) * 512U + col;
        store_smem_bf16x8(s_gamma[warp], 0, lane, load_bf16x8(gp));
        store_smem_bf16x8(s_gamma[warp], 4, lane, load_bf16x8(gp + 8));
    }
    for (int i = tid; i < 1024; i += 128) {
        s_dg[i >> 5][i & 31] = 0.0f;
        s_db[i >> 5][i & 31] = 0.0f;
    }
    if constexpr (kAccRightBias) {
        for (int i = tid; i < 512; i += 128) {
            s_rb.buf[i >> 5][i & 31] = 0.0f;
        }
    }
    __syncthreads();

    auto stats8 = [&](const Bf16x8& xv,
                      const Bf16x8& yv,
                      const Bf16x8& gv,
                      float m,
                      float rs,
                      int base,
                      float& s1,
                      float& s2) {
        auto pair = [&](int o, __nv_bfloat162 x2, __nv_bfloat162 y2, __nv_bfloat162 g2) {
            const float2 xf = __bfloat1622float2(x2), yf = __bfloat1622float2(y2);
            const float2 gf = __bfloat1622float2(g2);
            const float xh0 = (xf.x - m) * rs, xh1 = (xf.y - m) * rs;
            const float dg0 = yf.x * gf.x, dg1 = yf.y * gf.y;
            s1 += dg0 + dg1;
            s2 += dg0 * xh0 + dg1 * xh1;
            atomicAdd(&s_dg[base + o][lane], yf.x * xh0);
            atomicAdd(&s_dg[base + o + 1][lane], yf.y * xh1);
            atomicAdd(&s_db[base + o][lane], yf.x);
            atomicAdd(&s_db[base + o + 1][lane], yf.y);
        };
        pair(0, xv.v0, yv.v0, gv.v0);
        pair(2, xv.v1, yv.v1, gv.v1);
        pair(4, xv.v2, yv.v2, gv.v2);
        pair(6, xv.v3, yv.v3, gv.v3);
    };

    for (int row = static_cast<int>(blockIdx.x) * 4 + warp; row < a.rows;
         row += static_cast<int>(gridDim.x) * 4) {
        std::size_t off0 = 0U, off1 = 0U;
        if constexpr (kGather) {
            const std::size_t base =
                static_cast<std::size_t>(row) * static_cast<std::size_t>(a.seq_len) * 512U;
            off0 = base + static_cast<std::size_t>(a.idx0) * 512U + static_cast<std::size_t>(col);
            off1 = base + static_cast<std::size_t>(a.idx1) * 512U + static_cast<std::size_t>(col);
        } else {
            off0 = static_cast<std::size_t>(row) * 512U + static_cast<std::size_t>(col);
            off1 = off0;
        }
        const std::size_t foff =
            static_cast<std::size_t>(row) * 1024U + static_cast<std::size_t>(col);
        const __nv_bfloat16* s1_base = kGather ? a.src0 : a.src1;
        __nv_bfloat16* d1_base = kGather ? a.dst0 : a.dst1;

        const Bf16x16 lv = load_bf16x16_stream(a.src0 + off0);
        const Bf16x16 rv = load_bf16x16_stream(s1_base + off1);
        const Bf16x16 dyl = load_bf16x16_stream(a.dy + foff);
        const Bf16x16 dyr = load_bf16x16_stream(a.dy + foff + 512U);
        const float m = a.mean[row], rs = a.rstd[row];
        float s1 = 0.0f, s2 = 0.0f;
        stats8(lv.lo, dyl.lo, load_smem_bf16x8(s_gamma[0], 0, lane), m, rs, 0, s1, s2);
        stats8(lv.hi, dyl.hi, load_smem_bf16x8(s_gamma[0], 4, lane), m, rs, 8, s1, s2);
        stats8(rv.lo, dyr.lo, load_smem_bf16x8(s_gamma[1], 0, lane), m, rs, 16, s1, s2);
        stats8(rv.hi, dyr.hi, load_smem_bf16x8(s_gamma[1], 4, lane), m, rs, 24, s1, s2);
        s1 = warp_sum(s1) * (1.0f / 1024.0f);
        s2 = warp_sum(s2) * (1.0f / 1024.0f);

        auto emit8 = [&](const Bf16x8& xv,
                         const Bf16x8& yv,
                         const Bf16x8& gv,
                         const Bf16x8& pv,
                         bool acc_rb,
                         int rb_base) {
            auto pair = [&](int o,
                            __nv_bfloat162 x2,
                            __nv_bfloat162 y2,
                            __nv_bfloat162 g2,
                            __nv_bfloat162 p2) {
                const float2 xf = __bfloat1622float2(x2), yf = __bfloat1622float2(y2);
                const float2 gf = __bfloat1622float2(g2);
                float o0 = rs * (yf.x * gf.x - s1 - ((xf.x - m) * rs) * s2);
                float o1 = rs * (yf.y * gf.y - s1 - ((xf.y - m) * rs) * s2);
                if constexpr (kAddOut) {
                    const float2 pf = __bfloat1622float2(p2);
                    o0 += pf.x;
                    o1 += pf.y;
                }
                if constexpr (kAccRightBias) {
                    if (acc_rb) {
                        atomicAdd(&s_rb.buf[rb_base + o][lane], o0);
                        atomicAdd(&s_rb.buf[rb_base + o + 1][lane], o1);
                    }
                }
                return __floats2bfloat162_rn(o0, o1);
            };
            Bf16x8 out{};
            out.v0 = pair(0, xv.v0, yv.v0, gv.v0, pv.v0);
            out.v1 = pair(2, xv.v1, yv.v1, gv.v1, pv.v1);
            out.v2 = pair(4, xv.v2, yv.v2, gv.v2, pv.v2);
            out.v3 = pair(6, xv.v3, yv.v3, gv.v3, pv.v3);
            return out;
        };
        {
            Bf16x16 pl{};
            if constexpr (kAddOut) {
                pl = load_bf16x16_evict_last(a.dst0 + off0);
            }
            const Bf16x16 ol{
                emit8(lv.lo, dyl.lo, load_smem_bf16x8(s_gamma[0], 0, lane), pl.lo, false, 0),
                emit8(lv.hi, dyl.hi, load_smem_bf16x8(s_gamma[0], 4, lane), pl.hi, false, 0)
            };
            if constexpr (kGather) {
                store_bf16x16_evict_last(a.dst0 + off0, ol);
            } else {
                store_bf16x16_stream(a.dst0 + off0, ol);
            }
        }
        {
            Bf16x16 pr{};
            if constexpr (kAddOut) {
                pr = load_bf16x16_evict_last(d1_base + off1);
            }
            const Bf16x16 or_v{
                emit8(rv.lo, dyr.lo, load_smem_bf16x8(s_gamma[1], 0, lane), pr.lo, true, 0),
                emit8(rv.hi, dyr.hi, load_smem_bf16x8(s_gamma[1], 4, lane), pr.hi, true, 8)
            };
            if constexpr (kGather) {
                store_bf16x16_evict_last(d1_base + off1, or_v);
            } else {
                store_bf16x16_stream(d1_base + off1, or_v);
            }
        }
    }
    __syncthreads();

    for (int i = tid; i < 1024; i += 128) {
        const int j = i >> 5, cl = i & 31;
        const int col_out = (j < 16) ? (cl * 16 + j) : (512 + cl * 16 + (j - 16));
        if (s_dg[j][cl] != 0.0f) {
            atomicAdd(&a.dgamma_f32[col_out], s_dg[j][cl]);
        }
        if (s_db[j][cl] != 0.0f) {
            atomicAdd(&a.dbeta_f32[col_out], s_db[j][cl]);
        }
    }
    if constexpr (kAccRightBias) {
        for (int i = tid; i < 512; i += 128) {
            const float r = s_rb.buf[i >> 5][i & 31];
            if (r != 0.0f) {
                atomicAdd(&a.d_right_bias_grad_f32[(i & 31) * 16 + (i >> 5)], r);
            }
        }
    }
}

}  // namespace

namespace detail {

void launch_cat2_ln_bwd_bf16_non_d128(
    const __nv_bfloat16* dy,
    const __nv_bfloat16* left,
    const __nv_bfloat16* right,
    const __nv_bfloat16* gamma,
    const float* mean,
    const float* rstd,
    __nv_bfloat16* d_left,
    __nv_bfloat16* d_right,
    float* dgamma_f32,
    float* dbeta_f32,
    float* d_right_bias_grad_f32,
    bool has_fp8,
    int rows,
    int half_width,
    cudaStream_t stream
) {
    if (half_width == 512 && !has_fp8 && ptr_aligned32(dy) && ptr_aligned32(left) &&
        ptr_aligned32(right) && ptr_aligned32(d_left) && ptr_aligned32(d_right) &&
        ptr_aligned16(gamma)) {
        const unsigned int need = (static_cast<unsigned int>(rows) + 3U) / 4U;
        const unsigned int cap = query_device_profile().sm_grid(4U);
        const unsigned int blocks = (need < cap) ? need : cap;
        const PairLnBwd512Args args{
            dy,
            left,
            right,
            gamma,
            mean,
            rstd,
            d_left,
            d_right,
            dgamma_f32,
            dbeta_f32,
            d_right_bias_grad_f32,
            rows,
            0,
            0,
            0
        };
        if (d_right_bias_grad_f32 != nullptr) {
            pair_ln_bwd_bf16_w512_kernel<false, false, true><<<blocks, 128U, 0U, stream>>>(args);
        } else {
            pair_ln_bwd_bf16_w512_kernel<false, false, false><<<blocks, 128U, 0U, stream>>>(args);
        }
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(rows) + 31U) / 32U;
    pair_ln_bwd_generic_kernel<__nv_bfloat16, false, false><<<blocks, 128U, 0U, stream>>>(
        dy,
        left,
        right,
        gamma,
        mean,
        rstd,
        d_left,
        d_right,
        dgamma_f32,
        dbeta_f32,
        rows,
        0,
        0,
        0,
        half_width
    );
    if (d_right_bias_grad_f32 != nullptr) {
        launch_bias_grad_bf16(d_right, d_right_bias_grad_f32, rows, half_width, stream);
    }
}

}  // namespace detail

void launch_cat2_ln_bwd_fp32(
    const float* dy,
    const float* left,
    const float* right,
    const float* gamma,
    const float* mean,
    const float* rstd,
    float* d_left,
    float* d_right,
    float* dgamma_f32,
    float* dbeta_f32,
    int rows,
    int half_width,
    cudaStream_t stream
) {
    if (rows <= 0) {
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(rows) + 31U) / 32U;
    pair_ln_bwd_generic_kernel<float, false, false><<<blocks, 128U, 0U, stream>>>(
        dy,
        left,
        right,
        gamma,
        mean,
        rstd,
        d_left,
        d_right,
        dgamma_f32,
        dbeta_f32,
        rows,
        0,
        0,
        0,
        half_width
    );
}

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
    auto run_bool = [&](auto&& fn) {
        add_to_d_encoded ? fn(std::true_type{}) : fn(std::false_type{});
    };
    if (width == 128) {
        const unsigned int blocks = (static_cast<unsigned int>(batch) + 63U) / 64U;
        run_bool([&](auto add_tag) {
            gather_pair_ln_bwd_bf16_d128_kernel<add_tag.value><<<blocks, 128, 0, stream>>>(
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
        });
        return;
    }
    if (width == 512 && idx0 != idx1 && ptr_aligned32(dy) && ptr_aligned32(encoded) &&
        ptr_aligned32(d_encoded) && ptr_aligned16(gamma)) {
        const unsigned int need = (static_cast<unsigned int>(batch) + 3U) / 4U;
        const DeviceProfile& prof = query_device_profile();
        const unsigned int cap = prof.is_g4 ? std::max<unsigned int>(64U, prof.sm_grid(2U)) : 64U;
        const unsigned int blocks = (need < cap) ? need : cap;
        const PairLnBwd512Args args{
            dy,
            encoded,
            nullptr,
            gamma,
            mean,
            rstd,
            d_encoded,
            nullptr,
            dgamma_f32,
            dbeta_f32,
            nullptr,
            batch,
            seq_len,
            idx0,
            idx1
        };
        run_bool([&](auto add_tag) {
            pair_ln_bwd_bf16_w512_kernel<true, add_tag.value, false>
                <<<blocks, 128U, 0U, stream>>>(args);
        });
        return;
    }
    const unsigned int blocks = (static_cast<unsigned int>(batch) + 31U) / 32U;
    run_bool([&](auto add_tag) {
        pair_ln_bwd_generic_kernel<__nv_bfloat16, true, add_tag.value><<<blocks, 128, 0, stream>>>(
            dy,
            encoded,
            nullptr,
            gamma,
            mean,
            rstd,
            d_encoded,
            nullptr,
            dgamma_f32,
            dbeta_f32,
            batch,
            seq_len,
            idx0,
            idx1,
            width
        );
    });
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
    auto run = [&](auto add_tag) {
        pair_ln_bwd_generic_kernel<float, true, add_tag.value><<<blocks, 128, 0, stream>>>(
            dy,
            encoded,
            nullptr,
            gamma,
            mean,
            rstd,
            d_encoded,
            nullptr,
            dgamma_f32,
            dbeta_f32,
            batch,
            seq_len,
            idx0,
            idx1,
            width
        );
    };
    add_to_d_encoded ? run(std::true_type{}) : run(std::false_type{});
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
