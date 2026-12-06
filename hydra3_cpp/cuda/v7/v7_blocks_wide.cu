#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "detail/ln_common.cuh"
#include "detail/v7_common.cuh"
#include "hydra3/g4_profile.hpp"
#include "hydra3/kernels/g4/v7_ln_g4.cuh"

namespace hydra3::kernels::detail {

namespace {

__device__ __forceinline__ void accum_gate_head_u4(
    const uint4& wv,
    float2 x01,
    float2 x23,
    float2 x45,
    float2 x67,
    float& dot
) {
    const float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    const float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
    const float2 w45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
    const float2 w67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
    dot = fmaf(x01.x, w01.x, dot);
    dot = fmaf(x01.y, w01.y, dot);
    dot = fmaf(x23.x, w23.x, dot);
    dot = fmaf(x23.y, w23.y, dot);
    dot = fmaf(x45.x, w45.x, dot);
    dot = fmaf(x45.y, w45.y, dot);
    dot = fmaf(x67.x, w67.x, dot);
    dot = fmaf(x67.y, w67.y, dot);
}

__device__ __forceinline__ void scale_gate_chunk(
    float g,
    std::size_t row_off,
    int vc,
    const __nv_bfloat16* attn_o_pre,
    __nv_bfloat16* attn_o_out,
    bool emit_fp8,
    std::uint8_t* attn_o_fp8_out,
    float inv_scale,
    float& local_max
) {
    const std::size_t out_off = row_off + static_cast<std::size_t>(vc) * 8U;
    const Bf16x8 av = load_bf16x8(attn_o_pre + out_off);
    const float2 a01 = __bfloat1622float2(av.v0);
    const float2 a23 = __bfloat1622float2(av.v1);
    const float2 a45 = __bfloat1622float2(av.v2);
    const float2 a67 = __bfloat1622float2(av.v3);
    const float o0 = a01.x * g;
    const float o1 = a01.y * g;
    const float o2 = a23.x * g;
    const float o3 = a23.y * g;
    const float o4 = a45.x * g;
    const float o5 = a45.y * g;
    const float o6 = a67.x * g;
    const float o7 = a67.y * g;
    if (attn_o_out != nullptr) {
        store_bf16x8(attn_o_out + out_off, o0, o1, o2, o3, o4, o5, o6, o7);
    }
    if (emit_fp8) {
        store_fp8x8_e4m3(attn_o_fp8_out + out_off, inv_scale, o0, o1, o2, o3, o4, o5, o6, o7);
        const float m0 = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
        const float m1 = fmaxf(fmaxf(fabsf(o4), fabsf(o5)), fmaxf(fabsf(o6), fabsf(o7)));
        local_max = fmaxf(local_max, fmaxf(m0, m1));
    }
}

template <int kFixedHeads = 0, int kFixedWidth = 0>
__global__ __launch_bounds__(128, 8) void g1_attn_gate_fwd_bf16_vec8_kernel(
    const __nv_bfloat16* attn_o_pre,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ b_gate,
    __nv_bfloat16* attn_o_out,
    float* __restrict__ gate_probs_out,
    std::uint8_t* __restrict__ attn_o_fp8_out,
    const float* __restrict__ d_inv_scale,
    std::uint32_t* __restrict__ d_amax_cur,
    int rows,
    int width,
    int heads,
    int rows_per_warp
) {
    extern __shared__ uint4 s_w[];
    __shared__ float s_b[8];
    __shared__ float s_g[4][8];
    __shared__ float s_max[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int w_val = (kFixedWidth > 0) ? kFixedWidth : width;
    const int vec_w = w_val >> 3;
    const int hd_vec = (w_val / ((kFixedHeads > 0) ? kFixedHeads : heads)) >> 3;
    const int h_cnt = (kFixedHeads > 0) ? kFixedHeads : heads;

    const auto* wg_u4 = reinterpret_cast<const uint4*>(w_gate);
    const int w_tot = h_cnt * vec_w;
    for (int idx = tid; idx < w_tot; idx += 128) {
        s_w[idx] = wg_u4[idx];
    }
    if (tid < h_cnt) {
        s_b[tid] = (b_gate != nullptr) ? __bfloat162float(b_gate[tid]) : 0.0f;
    }
    __syncthreads();

    const bool emit_fp8 = (attn_o_fp8_out != nullptr);
    const float inv_scale = emit_fp8 ? *d_inv_scale : 0.0f;
    float local_max = 0.0f;

    for (int r_off = 0; r_off < rows_per_warp; ++r_off) {
        const int row =
            static_cast<int>(blockIdx.x) * (4 * rows_per_warp) + warp * rows_per_warp + r_off;
        if (row >= rows) {
            break;
        }
        const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(w_val);
        const auto* x_row_u4 = reinterpret_cast<const uint4*>(x_in + row_off);

        float d[8]{};
        for (int vc = lane; vc < vec_w; vc += 32) {
            const uint4 xv = x_row_u4[vc];
            const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 x45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 x67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            if constexpr (kFixedHeads > 0) {
#pragma unroll
                for (int h = 0; h < kFixedHeads; ++h) {
                    accum_gate_head_u4(s_w[h * vec_w + vc], x01, x23, x45, x67, d[h]);
                }
            } else {
                unroll_k<0, 8>([&](auto h_tag) {
                    constexpr int h = decltype(h_tag)::value;
                    if (h < heads) {
                        accum_gate_head_u4(s_w[h * vec_w + vc], x01, x23, x45, x67, d[h]);
                    }
                });
            }
        }

        if constexpr (kFixedHeads > 0) {
#pragma unroll
            for (int h = 0; h < kFixedHeads; ++h) {
                const float s = warp_sum(d[h]);
                if (lane == 0) {
                    const float g = 1.0f / (1.0f + expf(-(s + s_b[h])));
                    s_g[warp][h] = g;
                    if (gate_probs_out != nullptr) {
                        gate_probs_out
                            [static_cast<std::size_t>(row) * static_cast<std::size_t>(kFixedHeads) +
                             static_cast<std::size_t>(h)] = g;
                    }
                }
            }
        } else {
            unroll_k<0, 8>([&](auto h_tag) {
                constexpr int h = decltype(h_tag)::value;
                if (h < heads) {
                    const float s = warp_sum(d[h]);
                    if (lane == 0) {
                        const float g = 1.0f / (1.0f + expf(-(s + s_b[h])));
                        s_g[warp][h] = g;
                        if (gate_probs_out != nullptr) {
                            gate_probs_out
                                [static_cast<std::size_t>(row) * static_cast<std::size_t>(heads) +
                                 static_cast<std::size_t>(h)] = g;
                        }
                    }
                }
            });
        }
        __syncwarp();

        if constexpr (kFixedHeads == 8 && kFixedWidth == 512) {
            scale_gate_chunk(
                s_g[warp][lane >> 3],
                row_off,
                lane,
                attn_o_pre,
                attn_o_out,
                emit_fp8,
                attn_o_fp8_out,
                inv_scale,
                local_max
            );
            scale_gate_chunk(
                s_g[warp][4 + (lane >> 3)],
                row_off,
                lane + 32,
                attn_o_pre,
                attn_o_out,
                emit_fp8,
                attn_o_fp8_out,
                inv_scale,
                local_max
            );
        } else {
            for (int vc = lane; vc < vec_w; vc += 32) {
                scale_gate_chunk(
                    s_g[warp][vc / hd_vec],
                    row_off,
                    vc,
                    attn_o_pre,
                    attn_o_out,
                    emit_fp8,
                    attn_o_fp8_out,
                    inv_scale,
                    local_max
                );
            }
        }
    }

    if (emit_fp8) {
        local_max = warp_max_ln(local_max);
        if (lane == 0) {
            s_max[warp] = local_max;
        }
        __syncthreads();
        if (tid == 0 && d_amax_cur != nullptr) {
            const float cta_max = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
            if (isfinite(cta_max)) {
                const std::uint32_t u = __float_as_uint(cta_max);
                if (u > *d_amax_cur) {
                    atomicMax(d_amax_cur, u);
                }
            }
        }
    }
}

__global__ __launch_bounds__(128) void g1_attn_gate_bwd_bf16_hd64_kernel(
    const __nv_bfloat16* d_y,
    const __nv_bfloat16* __restrict__ attn_o_pre,
    const float* __restrict__ gate_probs,
    __nv_bfloat16* d_attn_o_pre_out,
    float* __restrict__ d_z_out,
    float* __restrict__ d_b_gate_f32,
    int rows,
    int width,
    int heads
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int subwarp = tid >> 3;  // 0..15
    const int sublane = tid & 7;  // 0..7
    const int h = static_cast<int>(blockIdx.y);
    const int row_base = static_cast<int>(blockIdx.x) * 64 + subwarp * 4;

    float db_local = 0.0f;
    for (int r_off = 0; r_off < 4; ++r_off) {
        const int row = row_base + r_off;
        const bool valid = (row < rows);
        float dg = 0.0f;
        if (valid) {
            const float g = gate_probs
                [static_cast<std::size_t>(row) * static_cast<std::size_t>(heads) +
                 static_cast<std::size_t>(h)];
            const std::size_t h_off =
                static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(h) * 64U + static_cast<std::size_t>(sublane) * 8U;
            const Bf16x8 dyv = load_bf16x8(d_y + h_off);
            const Bf16x8 pv = load_bf16x8(attn_o_pre + h_off);
            const float2 y01 = __bfloat1622float2(dyv.v0);
            const float2 y23 = __bfloat1622float2(dyv.v1);
            const float2 y45 = __bfloat1622float2(dyv.v2);
            const float2 y67 = __bfloat1622float2(dyv.v3);
            const float2 p01 = __bfloat1622float2(pv.v0);
            const float2 p23 = __bfloat1622float2(pv.v1);
            const float2 p45 = __bfloat1622float2(pv.v2);
            const float2 p67 = __bfloat1622float2(pv.v3);
            dg = (y01.x * p01.x + y01.y * p01.y) + (y23.x * p23.x + y23.y * p23.y) +
                (y45.x * p45.x + y45.y * p45.y) + (y67.x * p67.x + y67.y * p67.y);
            if (d_attn_o_pre_out != nullptr) {
                store_bf16x8(
                    d_attn_o_pre_out + h_off,
                    y01.x * g,
                    y01.y * g,
                    y23.x * g,
                    y23.y * g,
                    y45.x * g,
                    y45.y * g,
                    y67.x * g,
                    y67.y * g
                );
            }
        }
        dg += __shfl_xor_sync(kFullMask, dg, 1);
        dg += __shfl_xor_sync(kFullMask, dg, 2);
        dg += __shfl_xor_sync(kFullMask, dg, 4);
        if (valid && sublane == 0) {
            const float g = gate_probs
                [static_cast<std::size_t>(row) * static_cast<std::size_t>(heads) +
                 static_cast<std::size_t>(h)];
            const float dz = dg * g * (1.0f - g);
            d_z_out
                [static_cast<std::size_t>(row) * static_cast<std::size_t>(heads) +
                 static_cast<std::size_t>(h)] = dz;
            db_local += dz;
        }
    }

    if (d_b_gate_f32 != nullptr) {
        __shared__ float sb[16];
        if (sublane == 0) {
            sb[subwarp] = db_local;
        }
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                tot += sb[k];
            }
            if (tot != 0.0f) {
                atomicAdd(&d_b_gate_f32[h], tot);
            }
        }
    }
}

__global__ __launch_bounds__(128) void g1_gate_proj_dx_bf16_vec8_kernel(
    const float* __restrict__ d_z,
    const __nv_bfloat16* __restrict__ w_gate,
    __nv_bfloat16* __restrict__ d_x_in_inout,
    int rows,
    int width,
    int heads
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= rows) {
        return;
    }

    __shared__ float s_dz[4][8];
    if (lane < heads) {
        s_dz[warp][lane] =
            d_z[static_cast<std::size_t>(row) * static_cast<std::size_t>(heads) +
                static_cast<std::size_t>(lane)];
    }
    __syncwarp();

    const int vec_w = width >> 3;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(width);
    for (int vc = lane; vc < vec_w; vc += 32) {
        const std::size_t col_off = static_cast<std::size_t>(vc) * 8U;
        const Bf16x8 xv = load_bf16x8(d_x_in_inout + row_off + col_off);
        const float2 x01 = __bfloat1622float2(xv.v0);
        const float2 x23 = __bfloat1622float2(xv.v1);
        const float2 x45 = __bfloat1622float2(xv.v2);
        const float2 x67 = __bfloat1622float2(xv.v3);
        float a0 = x01.x, a1 = x01.y, a2 = x23.x, a3 = x23.y;
        float a4 = x45.x, a5 = x45.y, a6 = x67.x, a7 = x67.y;
        for (int h = 0; h < heads; ++h) {
            const float dz = s_dz[warp][h];
            const Bf16x8 wv = load_bf16x8(
                w_gate + static_cast<std::size_t>(h) * static_cast<std::size_t>(width) + col_off
            );
            const float2 w01 = __bfloat1622float2(wv.v0);
            const float2 w23 = __bfloat1622float2(wv.v1);
            const float2 w45 = __bfloat1622float2(wv.v2);
            const float2 w67 = __bfloat1622float2(wv.v3);
            a0 = fmaf(dz, w01.x, a0);
            a1 = fmaf(dz, w01.y, a1);
            a2 = fmaf(dz, w23.x, a2);
            a3 = fmaf(dz, w23.y, a3);
            a4 = fmaf(dz, w45.x, a4);
            a5 = fmaf(dz, w45.y, a5);
            a6 = fmaf(dz, w67.x, a6);
            a7 = fmaf(dz, w67.y, a7);
        }
        store_bf16x8(d_x_in_inout + row_off + col_off, a0, a1, a2, a3, a4, a5, a6, a7);
    }
}

template <int kN>
struct DwAcc {
    float v[static_cast<std::size_t>(kN)]{};
};

template <int kFixedHeads, bool kUseVec256>
constexpr int g1_dw_min_blocks() noexcept {
    if constexpr (!kUseVec256) {
        return 6;
    } else if constexpr (kFixedHeads > 0 && kFixedHeads <= 4) {
        return 5;
    } else {
        return 3;
    }
}

template <int kFixedHeads = 0, bool kUseVec256 = false>
__global__
__launch_bounds__(128, g1_dw_min_blocks<kFixedHeads, kUseVec256>()) void g1_gate_proj_dw_bf16_vec4_kernel(
    const float* __restrict__ d_z,
    const __nv_bfloat16* __restrict__ x_in,
    float* __restrict__ d_w_gate_f32,
    int rows,
    int width,
    int heads
) {
    constexpr int kAccHeads = (kFixedHeads > 0) ? kFixedHeads : 8;
    constexpr int kElems = kUseVec256 ? 16 : 4;
    constexpr int kTileCols = kElems * 32;
    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int col_base = static_cast<int>(blockIdx.x) * kTileCols;
    const int col = col_base + tx * kElems;
    const int row_start = static_cast<int>(blockIdx.y) * 4 + ty;
    const int row_stride = static_cast<int>(gridDim.y) * 4;
    const int h_cnt = (kFixedHeads > 0) ? kFixedHeads : heads;

    DwAcc<kElems> acc[kAccHeads]{};
    auto accum_pair = [&](auto p_tag, __nv_bfloat162 x2, const float* dz_r) {
        constexpr int kOff = decltype(p_tag)::value * 2;
        const float2 xf = __bfloat1622float2(x2);
        unroll_k<0, kAccHeads>([&](auto h_tag) {
            constexpr int kH = decltype(h_tag)::value;
            if constexpr (kFixedHeads > 0) {
                const float z = __ldg(dz_r + kH);
                acc[kH].v[kOff] = fmaf(z, xf.x, acc[kH].v[kOff]);
                acc[kH].v[kOff + 1] = fmaf(z, xf.y, acc[kH].v[kOff + 1]);
            } else if (kH < heads) {
                const float z = __ldg(dz_r + kH);
                acc[kH].v[kOff] = fmaf(z, xf.x, acc[kH].v[kOff]);
                acc[kH].v[kOff + 1] = fmaf(z, xf.y, acc[kH].v[kOff + 1]);
            }
        });
    };

    for (int r = row_start; r < rows; r += row_stride) {
        const std::size_t x_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(width) +
            static_cast<std::size_t>(col);
        const float* dz_r = d_z + static_cast<std::size_t>(r) * static_cast<std::size_t>(h_cnt);
        if constexpr (kUseVec256) {
            const Bf16x16 xv = load_bf16x16_stream(x_in + x_off);
            accum_pair(std::integral_constant<int, 0>{}, xv.lo.v0, dz_r);
            accum_pair(std::integral_constant<int, 1>{}, xv.lo.v1, dz_r);
            accum_pair(std::integral_constant<int, 2>{}, xv.lo.v2, dz_r);
            accum_pair(std::integral_constant<int, 3>{}, xv.lo.v3, dz_r);
            accum_pair(std::integral_constant<int, 4>{}, xv.hi.v0, dz_r);
            accum_pair(std::integral_constant<int, 5>{}, xv.hi.v1, dz_r);
            accum_pair(std::integral_constant<int, 6>{}, xv.hi.v2, dz_r);
            accum_pair(std::integral_constant<int, 7>{}, xv.hi.v3, dz_r);
        } else {
            const Bf16x4 xv = load_bf16x4(x_in + x_off);
            accum_pair(std::integral_constant<int, 0>{}, xv.lo, dz_r);
            accum_pair(std::integral_constant<int, 1>{}, xv.hi, dz_r);
        }
    }

    __shared__ float s_red[4U][static_cast<std::size_t>(kElems)][33U];
    const int tid = ty * 32 + tx;
    unroll_k<0, kAccHeads>([&](auto h_tag) {
        constexpr int kH = decltype(h_tag)::value;
        if (kFixedHeads > 0 || kH < heads) {
            unroll_k<0, kElems>([&](auto j) {
                s_red[ty][j.value][tx] = acc[kH].v[j.value];
            });
            __syncthreads();
            for (int c = tid; c < kTileCols; c += 128) {
                const int cl = c / kElems;
                const int j = c & (kElems - 1);
                const float tot =
                    s_red[0][j][cl] + s_red[1][j][cl] + s_red[2][j][cl] + s_red[3][j][cl];
                if (tot != 0.0f) {
                    atomicAdd(
                        &d_w_gate_f32
                            [static_cast<std::size_t>(kH) * static_cast<std::size_t>(width) +
                             static_cast<std::size_t>(col_base + c)],
                        tot
                    );
                }
            }
            __syncthreads();
        }
    });
}

__global__ __launch_bounds__(128) void g1_gate_proj_dw_bf16_vec_kernel(
    const float* __restrict__ d_z,
    const __nv_bfloat16* __restrict__ x_in,
    float* __restrict__ d_w_gate_f32,
    int rows,
    int width,
    int heads
) {
    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int col_base = static_cast<int>(blockIdx.x) * 64;
    const int col = col_base + tx * 2;
    const int row_start = static_cast<int>(blockIdx.y) * 4 + ty;
    const int row_stride = static_cast<int>(gridDim.y) * 4;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a04 = 0.0f, a05 = 0.0f, a06 = 0.0f, a07 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a14 = 0.0f, a15 = 0.0f, a16 = 0.0f, a17 = 0.0f;

    for (int r = row_start; r < rows; r += row_stride) {
        const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(
            x_in + static_cast<std::size_t>(r) * static_cast<std::size_t>(width) +
            static_cast<std::size_t>(col)
        );
        const float2 xf = __bfloat1622float2(x2);
        const float* dz_r = d_z + static_cast<std::size_t>(r) * static_cast<std::size_t>(heads);
        {
            const float z = dz_r[0];
            a00 = fmaf(z, xf.x, a00);
            a10 = fmaf(z, xf.y, a10);
        }
        if (heads > 1) {
            const float z = dz_r[1];
            a01 = fmaf(z, xf.x, a01);
            a11 = fmaf(z, xf.y, a11);
        }
        if (heads > 2) {
            const float z = dz_r[2];
            a02 = fmaf(z, xf.x, a02);
            a12 = fmaf(z, xf.y, a12);
        }
        if (heads > 3) {
            const float z = dz_r[3];
            a03 = fmaf(z, xf.x, a03);
            a13 = fmaf(z, xf.y, a13);
        }
        if (heads > 4) {
            const float z = dz_r[4];
            a04 = fmaf(z, xf.x, a04);
            a14 = fmaf(z, xf.y, a14);
        }
        if (heads > 5) {
            const float z = dz_r[5];
            a05 = fmaf(z, xf.x, a05);
            a15 = fmaf(z, xf.y, a15);
        }
        if (heads > 6) {
            const float z = dz_r[6];
            a06 = fmaf(z, xf.x, a06);
            a16 = fmaf(z, xf.y, a16);
        }
        if (heads > 7) {
            const float z = dz_r[7];
            a07 = fmaf(z, xf.x, a07);
            a17 = fmaf(z, xf.y, a17);
        }
    }

    __shared__ float s_red[4][64];
    auto flush_h = [&](int h, float v0, float v1) {
        if (h >= heads) {
            return;
        }
        s_red[ty][tx * 2 + 0] = v0;
        s_red[ty][tx * 2 + 1] = v1;
        __syncthreads();
        if (ty < 2) {
            const int c_loc = ty * 32 + tx;
            const float tot = s_red[0][c_loc] + s_red[1][c_loc] + s_red[2][c_loc] + s_red[3][c_loc];
            if (tot != 0.0f) {
                atomicAdd(
                    &d_w_gate_f32
                        [static_cast<std::size_t>(h) * static_cast<std::size_t>(width) +
                         static_cast<std::size_t>(col_base + c_loc)],
                    tot
                );
            }
        }
        __syncthreads();
    };
    flush_h(0, a00, a10);
    flush_h(1, a01, a11);
    flush_h(2, a02, a12);
    flush_h(3, a03, a13);
    flush_h(4, a04, a14);
    flush_h(5, a05, a15);
    flush_h(6, a06, a16);
    flush_h(7, a07, a17);
}

}  // namespace

bool try_launch_g1_attn_gate_fwd_bf16_wide(
    const __nv_bfloat16* attn_o_pre,
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* w_gate,
    const __nv_bfloat16* b_gate,
    __nv_bfloat16* attn_o_out,
    float* gate_probs_out,
    std::uint8_t* attn_o_fp8_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
) {
    if (heads <= 0 || heads > 8 || width <= 0 || width > 1024 || (width % heads) != 0 ||
        (width % 8) != 0) {
        return false;
    }
    const int hd = width / heads;
    if ((hd % 8) != 0 || !ptr_aligned16(attn_o_pre) || !ptr_aligned16(x_in) ||
        !ptr_aligned16(w_gate) || !ptr_aligned16(attn_o_out) || !ptr_aligned8(attn_o_fp8_out)) {
        return false;
    }
    const int rpw = std::clamp(rows / (query_device_profile().sm_grid_i(6) * 4), 1, 8);
    const unsigned int rows_per_cta = static_cast<unsigned int>(4 * rpw);
    const unsigned int blocks =
        (static_cast<unsigned int>(rows) + rows_per_cta - 1U) / rows_per_cta;
    const std::size_t smem_bytes =
        static_cast<std::size_t>(heads) * static_cast<std::size_t>(width >> 3) * sizeof(uint4);
    auto launch = [&](auto h_tag, auto w_tag) {
        g1_attn_gate_fwd_bf16_vec8_kernel<h_tag.value, w_tag.value>
            <<<blocks, 128U, smem_bytes, stream>>>(
                attn_o_pre,
                x_in,
                w_gate,
                b_gate,
                attn_o_out,
                gate_probs_out,
                attn_o_fp8_out,
                d_inv_scale,
                d_amax_cur,
                rows,
                width,
                heads,
                rpw
            );
    };
    if (heads == 8 && width == 512) {
        launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 512>{});
    } else if (heads == 8) {
        launch(std::integral_constant<int, 8>{}, std::integral_constant<int, 0>{});
    } else {
        launch(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
    }
    return true;
}

bool try_launch_g1_attn_gate_bwd_bf16_wide(
    const __nv_bfloat16* d_y,
    const __nv_bfloat16* attn_o_pre,
    const float* gate_probs,
    __nv_bfloat16* d_attn_o_pre_out,
    float* d_z_out,
    float* d_b_gate_f32,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
) {
    if (heads <= 0 || width <= 0 || (width % heads) != 0 || (width % 8) != 0) {
        return false;
    }
    const int hd = width / heads;
    if (hd != 64 || !ptr_aligned16(d_y) || !ptr_aligned16(attn_o_pre) ||
        !ptr_aligned16(d_attn_o_pre_out)) {
        return false;
    }
    const dim3 grid(
        (static_cast<unsigned int>(rows) + 63U) / 64U,
        static_cast<unsigned int>(heads)
    );
    g1_attn_gate_bwd_bf16_hd64_kernel<<<grid, 128U, 0U, stream>>>(
        d_y,
        attn_o_pre,
        gate_probs,
        d_attn_o_pre_out,
        d_z_out,
        d_b_gate_f32,
        rows,
        width,
        heads
    );
    return true;
}

bool try_launch_g1_gate_proj_dx_bf16_wide(
    const float* d_z,
    const __nv_bfloat16* w_gate,
    __nv_bfloat16* d_x_in_inout,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
) {
    if (heads <= 0 || heads > 8 || (width % 8) != 0 || !ptr_aligned16(w_gate) ||
        !ptr_aligned16(d_x_in_inout)) {
        return false;
    }
    const unsigned int blocks = (static_cast<unsigned int>(rows) + 3U) / 4U;
    g1_gate_proj_dx_bf16_vec8_kernel<<<blocks, 128U, 0U, stream>>>(
        d_z,
        w_gate,
        d_x_in_inout,
        rows,
        width,
        heads
    );
    return true;
}

bool try_launch_g1_gate_proj_dw_bf16_wide(
    const float* d_z,
    const __nv_bfloat16* x_in,
    float* d_w_gate_f32,
    int rows,
    int width,
    int heads,
    cudaStream_t stream
) {
    if (heads <= 0 || heads > 8 || (width % 64) != 0 ||
        ((reinterpret_cast<std::uintptr_t>(x_in) & 3U) != 0U)) {
        return false;
    }
    if (query_device_profile().is_g4 && width == 512 && (heads == 4 || heads == 8)) {
        const G1GateProjDwG4Params g4_p{d_z, x_in, d_w_gate_f32, rows, width, heads};
        if (launch_g1_gate_proj_dw_g4(g4_p, stream)) {
            return true;
        }
    }
    if ((width % 512) == 0 && ptr_aligned32(x_in)) {
        const unsigned int gx = static_cast<unsigned int>(width / 512);
        const int max_splits = std::max(
            1,
            query_device_profile().sm_grid_i((heads == 4) ? 5 : 3) / static_cast<int>(gx)
        );
        const int splits = std::clamp((rows + 15) / 16, 1, max_splits);
        const dim3 grid(gx, static_cast<unsigned int>(splits));
        if (heads == 8) {
            g1_gate_proj_dw_bf16_vec4_kernel<8, true>
                <<<grid, dim3(32U, 4U), 0U, stream>>>(d_z, x_in, d_w_gate_f32, rows, width, heads);
        } else if (heads == 4) {
            g1_gate_proj_dw_bf16_vec4_kernel<4, true>
                <<<grid, dim3(32U, 4U), 0U, stream>>>(d_z, x_in, d_w_gate_f32, rows, width, heads);
        } else {
            g1_gate_proj_dw_bf16_vec4_kernel<0, true>
                <<<grid, dim3(32U, 4U), 0U, stream>>>(d_z, x_in, d_w_gate_f32, rows, width, heads);
        }
        return true;
    }
    if ((width % 128) == 0 && ((reinterpret_cast<std::uintptr_t>(x_in) & 7U) == 0U)) {
        const int max_splits = std::max(1, query_device_profile().sm_grid_i(3) / 2);
        const int splits = std::clamp((rows + 15) / 16, 1, max_splits);
        const dim3 grid(static_cast<unsigned int>(width / 128), static_cast<unsigned int>(splits));
        if (heads == 8) {
            g1_gate_proj_dw_bf16_vec4_kernel<8, false>
                <<<grid, dim3(32U, 4U), 0U, stream>>>(d_z, x_in, d_w_gate_f32, rows, width, heads);
        } else {
            g1_gate_proj_dw_bf16_vec4_kernel<0, false>
                <<<grid, dim3(32U, 4U), 0U, stream>>>(d_z, x_in, d_w_gate_f32, rows, width, heads);
        }
        return true;
    }
    const int splits = std::clamp((rows + 15) / 16, 1, 32);
    const dim3 grid(static_cast<unsigned int>(width / 64), static_cast<unsigned int>(splits));
    g1_gate_proj_dw_bf16_vec_kernel<<<grid, dim3(32U, 4U), 0U, stream>>>(
        d_z,
        x_in,
        d_w_gate_f32,
        rows,
        width,
        heads
    );
    return true;
}

}  // namespace hydra3::kernels::detail
