#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "detail/mxfp8_common.cuh"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

// Persistent K=384, N=128 MXFP8 backward dX (E5M2 x E4M3) fused with LayerNorm
// backward, in-place residual gradient add, dgamma/dbeta/dbias_prev reduction,
// and optional FP8 E5M2 emission for the next backward GEMM.
template <bool kEmitFp8, bool kAccDxBias>
__global__ __launch_bounds__(256, 1) void mxfp8_n128_k384_dx_ln_bwd_kernel(
    const std::uint8_t* __restrict__ A_e5m2,
    const float* __restrict__ d_scale_a,
    const std::uint8_t* __restrict__ Bt_e4m3,
    const float* __restrict__ d_scale_b,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ gamma,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    __nv_bfloat16* __restrict__ d_res,
    float* __restrict__ dgamma_f32,
    float* __restrict__ dbeta_f32,
    float* __restrict__ dbias_prev_f32,
    std::uint8_t* __restrict__ dx_fp8_out,
    const float* __restrict__ d_inv_scale_out,
    std::uint32_t* __restrict__ d_amax_out,
    int M
) {
#if HYDRA3_SM120A_MXFP8
    using detail::cp_async_cg_16;
    using detail::f32x2_to_e5m2x2;
    using detail::kFullMask;
    using detail::ldmatrix_x4;
    using detail::mma_mxfp8_e5m2_e4m3;
    using detail::pack_64b_row_quad;
    using detail::transpose_4x4_u32;

    constexpr int kBM = 64;
    constexpr int kBN = 128;
    constexpr int kBK = 128;
    constexpr int kK = 384;
    constexpr int kKSteps = 3;

    extern __shared__ std::uint8_t smem_raw[];
    std::uint8_t* sB = smem_raw;
    std::uint8_t* sA0 = sB + kKSteps * kBN * kBK;
    std::uint8_t* sA1 = sA0 + kBM * kBK;
    auto* sLN = reinterpret_cast<float*>(sA1 + kBM * kBK);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m_worker = static_cast<int>(blockIdx.x);
    const int m_stride = static_cast<int>(gridDim.x);
    const int m_tiles = (M + kBM - 1) / kBM;
    if (m_worker >= m_tiles) {
        return;
    }

    const auto sB_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(sB));
    const auto sA_base0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(sA0));
    const auto sA_base1 = static_cast<std::uint32_t>(__cvta_generic_to_shared(sA1));

    const int load_c = tid & 7;
    const int load_r0 = tid >> 3;

#pragma unroll
    for (int kt = 0; kt < kKSteps; ++kt) {
        const std::uint32_t dst_kt = sB_base + static_cast<std::uint32_t>(kt * kBN * kBK);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = load_r0 + s * 32;
            const int c_swiz = load_c ^ (r & 7);
            cp_async_cg_16(
                dst_kt + static_cast<std::uint32_t>(r * kBK + (c_swiz << 4)),
                Bt_e4m3 + static_cast<std::size_t>(r) * kK +
                    static_cast<std::size_t>(kt * kBK + (load_c << 4))
            );
        }
    }

    auto issue_a = [&](int stage, int mt, int kt) {
        const std::uint32_t base = (stage == 0) ? sA_base0 : sA_base1;
        std::uint8_t* ptr = (stage == 0) ? sA0 : sA1;
        const int mb = mt * kBM;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int r = load_r0 + s * 32;
            const int gr = mb + r;
            const int c_swiz = load_c ^ (r & 7);
            if (gr < M) {
                cp_async_cg_16(
                    base + static_cast<std::uint32_t>(r * kBK + (c_swiz << 4)),
                    A_e5m2 + static_cast<std::size_t>(gr) * kK +
                        static_cast<std::size_t>(kt * kBK + (load_c << 4))
                );
            } else {
                *reinterpret_cast<uint4*>(ptr + r * kBK + (c_swiz << 4)) =
                    make_uint4(0U, 0U, 0U, 0U);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    issue_a(0, m_worker, 0);

    const int warp_m = (warp >> 1) * 16;
    const int half_n = warp & 1;
    const int warp_n = half_n * 64;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) << 3) + (lane & 7);
    const int b_lane_c = (lane >> 3) & 1;
    const int g_row = lane >> 2;
    const int q_id = lane & 3;
    const int g_col = q_id * 2;

    const float alpha = (*d_scale_a) * (*d_scale_b);
    const float inv_s = kEmitFp8 ? (*d_inv_scale_out) : 0.0f;
    float local_max = 0.0f;

    float g_lo[8];
    float g_hi[8];
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int c = warp_n + ni * 8 + g_col;
        const float2 gf =
            __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(gamma + c)));
        g_lo[ni] = gf.x;
        g_hi[ni] = gf.y;
    }

    float dg_lo[8]{};
    float dg_hi[8]{};
    float db_lo[8]{};
    float db_hi[8]{};
    float adx_lo[8]{};
    float adx_hi[8]{};

    int stage = 0;
    for (int mt = m_worker; mt < m_tiles; mt += m_stride) {
        float acc[8][4];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[ni][0] = 0.0f;
            acc[ni][1] = 0.0f;
            acc[ni][2] = 0.0f;
            acc[ni][3] = 0.0f;
        }

#pragma unroll
        for (int kt = 0; kt < kKSteps; ++kt) {
            const bool has_next_k = (kt + 1 < kKSteps);
            const int next_mt = mt + m_stride;
            if (has_next_k) {
                issue_a(stage ^ 1, mt, kt + 1);
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else if (next_mt < m_tiles) {
                issue_a(stage ^ 1, next_mt, 0);
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();

            const std::uint32_t cur_sA = (stage == 0) ? sA_base0 : sA_base1;
            const std::uint32_t cur_sB = sB_base + static_cast<std::uint32_t>(kt * kBN * kBK);
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_chunk = ks * 2;
                std::uint32_t a0 = 0U;
                std::uint32_t a1 = 0U;
                std::uint32_t a2 = 0U;
                std::uint32_t a3 = 0U;
                {
                    const int r = warp_m + a_lane_r;
                    const int c = (k_chunk + a_lane_c) ^ (r & 7);
                    ldmatrix_x4(
                        a0,
                        a1,
                        a2,
                        a3,
                        cur_sA + static_cast<std::uint32_t>(r * kBK + (c << 4))
                    );
                }
#pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const int n = warp_n + pair * 16 + b_lane_r;
                    const int c = (k_chunk + b_lane_c) ^ (n & 7);
                    std::uint32_t b00 = 0U;
                    std::uint32_t b01 = 0U;
                    std::uint32_t b10 = 0U;
                    std::uint32_t b11 = 0U;
                    ldmatrix_x4(
                        b00,
                        b01,
                        b10,
                        b11,
                        cur_sB + static_cast<std::uint32_t>(n * kBK + (c << 4))
                    );
                    mma_mxfp8_e5m2_e4m3(
                        acc[pair * 2 + 0][0],
                        acc[pair * 2 + 0][1],
                        acc[pair * 2 + 0][2],
                        acc[pair * 2 + 0][3],
                        a0,
                        a1,
                        a2,
                        a3,
                        b00,
                        b01
                    );
                    mma_mxfp8_e5m2_e4m3(
                        acc[pair * 2 + 1][0],
                        acc[pair * 2 + 1][1],
                        acc[pair * 2 + 1][2],
                        acc[pair * 2 + 1][3],
                        a0,
                        a1,
                        a2,
                        a3,
                        b10,
                        b11
                    );
                }
            }
            __syncthreads();
            stage ^= 1;
        }

        const int mb = mt * kBM;
        uint4 x_raw[2][2];
        uint4 dr_raw[2][2];
        float m_row[2];
        float rs_row[2];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int gr = mb + warp_m + g_row + sub * 8;
            const bool valid = (gr < M);
            const std::size_t row_off = static_cast<std::size_t>(gr) * 128U + warp_n;
            // Streaming loads (__ldcs) for one-shot saved forward activations so they
            // do not evict hot weights and recurring gradients from L2.
            x_raw[sub][0] = valid
                ? __ldcs(reinterpret_cast<const uint4*>(x_in + row_off + q_id * 8))
                : make_uint4(0U, 0U, 0U, 0U);
            x_raw[sub][1] = valid
                ? __ldcs(reinterpret_cast<const uint4*>(x_in + row_off + 32 + q_id * 8))
                : make_uint4(0U, 0U, 0U, 0U);
            dr_raw[sub][0] = valid ? *reinterpret_cast<const uint4*>(d_res + row_off + q_id * 8)
                                   : make_uint4(0U, 0U, 0U, 0U);
            dr_raw[sub][1] = valid
                ? *reinterpret_cast<const uint4*>(d_res + row_off + 32 + q_id * 8)
                : make_uint4(0U, 0U, 0U, 0U);
            m_row[sub] = valid ? __ldcs(mean_in + gr) : 0.0f;
            rs_row[sub] = valid ? __ldcs(rstd_in + gr) : 0.0f;
        }

        uint4 x_tr[2][2];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const int gr = mb + r;
            const bool valid = (gr < M);
            x_tr[sub][0] = transpose_4x4_u32(x_raw[sub][0], q_id);
            x_tr[sub][1] = transpose_4x4_u32(x_raw[sub][1], q_id);
            const std::uint32_t xu[8] = {
                x_tr[sub][0].x,
                x_tr[sub][0].y,
                x_tr[sub][0].z,
                x_tr[sub][0].w,
                x_tr[sub][1].x,
                x_tr[sub][1].y,
                x_tr[sub][1].z,
                x_tr[sub][1].w,
            };
            const float m = m_row[sub];
            const float rs = rs_row[sub];
            float s1 = 0.0f;
            float s2 = 0.0f;
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                __nv_bfloat162 xv{};
                std::memcpy(&xv, &xu[ni], sizeof(xv));
                const float2 xf = __bfloat1622float2(xv);
                const float xh0 = (xf.x - m) * rs;
                const float xh1 = (xf.y - m) * rs;
                const float dy0 = valid ? (acc[ni][sub * 2 + 0] * alpha) : 0.0f;
                const float dy1 = valid ? (acc[ni][sub * 2 + 1] * alpha) : 0.0f;
                dg_lo[ni] += dy0 * xh0;
                dg_hi[ni] += dy1 * xh1;
                db_lo[ni] += dy0;
                db_hi[ni] += dy1;
                const float gdy0 = dy0 * g_lo[ni];
                const float gdy1 = dy1 * g_hi[ni];
                acc[ni][sub * 2 + 0] = gdy0;
                acc[ni][sub * 2 + 1] = gdy1;
                s1 += gdy0 + gdy1;
                s2 += gdy0 * xh0 + gdy1 * xh1;
            }
            s1 += __shfl_xor_sync(kFullMask, s1, 1);
            s2 += __shfl_xor_sync(kFullMask, s2, 1);
            s1 += __shfl_xor_sync(kFullMask, s1, 2);
            s2 += __shfl_xor_sync(kFullMask, s2, 2);
            if (q_id == 0) {
                sLN[r * 4 + half_n * 2 + 0] = s1;
                sLN[r * 4 + half_n * 2 + 1] = s2;
            }
        }

        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const int gr = mb + r;
            const bool valid = (gr < M);
            const float s1 = (sLN[r * 4 + 0] + sLN[r * 4 + 2]) * (1.0f / 128.0f);
            const float s2 = (sLN[r * 4 + 1] + sLN[r * 4 + 3]) * (1.0f / 128.0f);
            const float m = m_row[sub];
            const float rs = rs_row[sub];
            const uint4 dr0 = transpose_4x4_u32(dr_raw[sub][0], q_id);
            const uint4 dr1 = transpose_4x4_u32(dr_raw[sub][1], q_id);
            const std::uint32_t xu[8] = {
                x_tr[sub][0].x,
                x_tr[sub][0].y,
                x_tr[sub][0].z,
                x_tr[sub][0].w,
                x_tr[sub][1].x,
                x_tr[sub][1].y,
                x_tr[sub][1].z,
                x_tr[sub][1].w,
            };
            const std::uint32_t dru[8] = {
                dr0.x,
                dr0.y,
                dr0.z,
                dr0.w,
                dr1.x,
                dr1.y,
                dr1.z,
                dr1.w,
            };
            std::uint32_t out_bf[8];
            std::uint16_t fp8_p[8];
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                __nv_bfloat162 xv{};
                __nv_bfloat162 pv{};
                std::memcpy(&xv, &xu[ni], sizeof(xv));
                std::memcpy(&pv, &dru[ni], sizeof(pv));
                const float2 xf = __bfloat1622float2(xv);
                const float2 pf = __bfloat1622float2(pv);
                const float xh0 = (xf.x - m) * rs;
                const float xh1 = (xf.y - m) * rs;
                const float dx0 =
                    valid ? (rs * (acc[ni][sub * 2 + 0] - s1 - xh0 * s2) + pf.x) : 0.0f;
                const float dx1 =
                    valid ? (rs * (acc[ni][sub * 2 + 1] - s1 - xh1 * s2) + pf.y) : 0.0f;
                if constexpr (kAccDxBias) {
                    adx_lo[ni] += dx0;
                    adx_hi[ni] += dx1;
                }
                if constexpr (kEmitFp8) {
                    local_max = fmaxf(local_max, fmaxf(fabsf(dx0), fabsf(dx1)));
                    fp8_p[ni] = f32x2_to_e5m2x2(dx0 * inv_s, dx1 * inv_s);
                }
                const __nv_bfloat162 dv = __floats2bfloat162_rn(dx0, dx1);
                std::memcpy(&out_bf[ni], &dv, sizeof(dv));
            }
            const uint4 st0 =
                transpose_4x4_u32(make_uint4(out_bf[0], out_bf[1], out_bf[2], out_bf[3]), q_id);
            const uint4 st1 =
                transpose_4x4_u32(make_uint4(out_bf[4], out_bf[5], out_bf[6], out_bf[7]), q_id);
            if (valid) {
                const std::size_t row_off = static_cast<std::size_t>(gr) * 128U + warp_n;
                *reinterpret_cast<uint4*>(d_res + row_off + q_id * 8) = st0;
                *reinterpret_cast<uint4*>(d_res + row_off + 32 + q_id * 8) = st1;
            }
            if constexpr (kEmitFp8) {
                const uint4 fp8_v = pack_64b_row_quad(fp8_p, q_id);
                if (valid) {
                    *reinterpret_cast<uint4*>(
                        dx_fp8_out + static_cast<std::size_t>(gr) * 128U + warp_n + q_id * 16
                    ) = fp8_v;
                }
            }
        }
    }

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    auto* s_red = reinterpret_cast<float*>(sA0);
    auto flush_vec = [&](const float lo_arr[8], const float hi_arr[8], float* dst) {
        if (dst == nullptr) {
            return;
        }
        __syncthreads();
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            float lo = lo_arr[ni];
            float hi = hi_arr[ni];
            lo += __shfl_xor_sync(kFullMask, lo, 4);
            hi += __shfl_xor_sync(kFullMask, hi, 4);
            lo += __shfl_xor_sync(kFullMask, lo, 8);
            hi += __shfl_xor_sync(kFullMask, hi, 8);
            lo += __shfl_xor_sync(kFullMask, lo, 16);
            hi += __shfl_xor_sync(kFullMask, hi, 16);
            if (g_row == 0) {
                const int c = warp_n + ni * 8 + g_col;
                s_red[(warp >> 1) * 128 + c] = lo;
                s_red[(warp >> 1) * 128 + c + 1] = hi;
            }
        }
        __syncthreads();
        if (tid < 128) {
            const float sum = s_red[tid] + s_red[128 + tid] + s_red[256 + tid] + s_red[384 + tid];
            if (sum != 0.0f) {
                atomicAdd(&dst[tid], sum);
            }
        }
    };

    flush_vec(dg_lo, dg_hi, dgamma_f32);
    flush_vec(db_lo, db_hi, dbeta_f32);
    if constexpr (kAccDxBias) {
        flush_vec(adx_lo, adx_hi, dbias_prev_f32);
    }

    if constexpr (kEmitFp8) {
        if (d_amax_out != nullptr) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                local_max = fmaxf(local_max, __shfl_xor_sync(kFullMask, local_max, off));
            }
            __syncthreads();
            if (lane == 0) {
                sLN[warp] = local_max;
            }
            __syncthreads();
            if (tid == 0) {
                float cm = sLN[0];
#pragma unroll
                for (int w = 1; w < 8; ++w) {
                    cm = fmaxf(cm, sLN[w]);
                }
                if (isfinite(cm)) {
                    const std::uint32_t u = __float_as_uint(cm);
                    if (u > *d_amax_out) {
                        atomicMax(d_amax_out, u);
                    }
                }
            }
        }
    }
#else
    (void)A_e5m2;
    (void)d_scale_a;
    (void)Bt_e4m3;
    (void)d_scale_b;
    (void)x_in;
    (void)gamma;
    (void)mean_in;
    (void)rstd_in;
    (void)d_res;
    (void)dgamma_f32;
    (void)dbeta_f32;
    (void)dbias_prev_f32;
    (void)dx_fp8_out;
    (void)d_inv_scale_out;
    (void)d_amax_out;
    (void)M;
#endif
}

// Persistent K=384, N=128 MXFP8 backward dX (E5M2 x E4M3 -> BF16) with
// resident 48 KiB sB and double-buffered sA in 64 KiB dynamic SMEM.
__global__ __launch_bounds__(256, 1) void mxfp8_n128_k384_dx_bf16_kernel(
    const std::uint8_t* __restrict__ A_e5m2,
    const float* __restrict__ d_scale_a,
    const std::uint8_t* __restrict__ Bt_e4m3,
    const float* __restrict__ d_scale_b,
    __nv_bfloat16* __restrict__ C_bf16,
    int M
) {
#if HYDRA3_SM120A_MXFP8
    using detail::cp_async_cg_16;
    using detail::ldmatrix_x4;
    using detail::mma_mxfp8_e5m2_e4m3;
    using detail::transpose_4x4_u32;

    constexpr int kBM = 64;
    constexpr int kBN = 128;
    constexpr int kBK = 128;
    constexpr int kK = 384;
    constexpr int kKSteps = 3;

    extern __shared__ std::uint8_t smem_raw[];
    std::uint8_t* sB = smem_raw;
    std::uint8_t* sA0 = sB + kKSteps * kBN * kBK;
    std::uint8_t* sA1 = sA0 + kBM * kBK;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m_worker = static_cast<int>(blockIdx.x);
    const int m_stride = static_cast<int>(gridDim.x);
    const int m_tiles = (M + kBM - 1) / kBM;
    if (m_worker >= m_tiles) {
        return;
    }

    const auto sB_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(sB));
    const auto sA_base0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(sA0));
    const auto sA_base1 = static_cast<std::uint32_t>(__cvta_generic_to_shared(sA1));

    const int load_c = tid & 7;
    const int load_r0 = tid >> 3;

#pragma unroll
    for (int kt = 0; kt < kKSteps; ++kt) {
        const std::uint32_t dst_kt = sB_base + static_cast<std::uint32_t>(kt * kBN * kBK);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = load_r0 + s * 32;
            const int c_swiz = load_c ^ (r & 7);
            cp_async_cg_16(
                dst_kt + static_cast<std::uint32_t>(r * kBK + (c_swiz << 4)),
                Bt_e4m3 + static_cast<std::size_t>(r) * kK +
                    static_cast<std::size_t>(kt * kBK + (load_c << 4))
            );
        }
    }

    auto issue_a = [&](int stage, int mt, int kt) {
        const std::uint32_t base = (stage == 0) ? sA_base0 : sA_base1;
        std::uint8_t* ptr = (stage == 0) ? sA0 : sA1;
        const int mb = mt * kBM;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int r = load_r0 + s * 32;
            const int gr = mb + r;
            const int c_swiz = load_c ^ (r & 7);
            if (gr < M) {
                cp_async_cg_16(
                    base + static_cast<std::uint32_t>(r * kBK + (c_swiz << 4)),
                    A_e5m2 + static_cast<std::size_t>(gr) * kK +
                        static_cast<std::size_t>(kt * kBK + (load_c << 4))
                );
            } else {
                *reinterpret_cast<uint4*>(ptr + r * kBK + (c_swiz << 4)) =
                    make_uint4(0U, 0U, 0U, 0U);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    issue_a(0, m_worker, 0);

    const int warp_m = (warp >> 1) * 16;
    const int warp_n = (warp & 1) * 64;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) << 3) + (lane & 7);
    const int b_lane_c = (lane >> 3) & 1;
    const int g_row = lane >> 2;
    const int q_id = lane & 3;
    const float alpha = (*d_scale_a) * (*d_scale_b);

    int stage = 0;
    for (int mt = m_worker; mt < m_tiles; mt += m_stride) {
        float acc[8][4];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[ni][0] = 0.0f;
            acc[ni][1] = 0.0f;
            acc[ni][2] = 0.0f;
            acc[ni][3] = 0.0f;
        }

#pragma unroll
        for (int kt = 0; kt < kKSteps; ++kt) {
            const bool has_next_k = (kt + 1 < kKSteps);
            const int next_mt = mt + m_stride;
            if (has_next_k) {
                issue_a(stage ^ 1, mt, kt + 1);
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else if (next_mt < m_tiles) {
                issue_a(stage ^ 1, next_mt, 0);
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();

            const std::uint32_t cur_sA = (stage == 0) ? sA_base0 : sA_base1;
            const std::uint32_t cur_sB = sB_base + static_cast<std::uint32_t>(kt * kBN * kBK);
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_chunk = ks * 2;
                std::uint32_t a0 = 0U;
                std::uint32_t a1 = 0U;
                std::uint32_t a2 = 0U;
                std::uint32_t a3 = 0U;
                {
                    const int r = warp_m + a_lane_r;
                    const int c = (k_chunk + a_lane_c) ^ (r & 7);
                    ldmatrix_x4(
                        a0,
                        a1,
                        a2,
                        a3,
                        cur_sA + static_cast<std::uint32_t>(r * kBK + (c << 4))
                    );
                }
#pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const int n = warp_n + pair * 16 + b_lane_r;
                    const int c = (k_chunk + b_lane_c) ^ (n & 7);
                    std::uint32_t b00 = 0U;
                    std::uint32_t b01 = 0U;
                    std::uint32_t b10 = 0U;
                    std::uint32_t b11 = 0U;
                    ldmatrix_x4(
                        b00,
                        b01,
                        b10,
                        b11,
                        cur_sB + static_cast<std::uint32_t>(n * kBK + (c << 4))
                    );
                    mma_mxfp8_e5m2_e4m3(
                        acc[pair * 2 + 0][0],
                        acc[pair * 2 + 0][1],
                        acc[pair * 2 + 0][2],
                        acc[pair * 2 + 0][3],
                        a0,
                        a1,
                        a2,
                        a3,
                        b00,
                        b01
                    );
                    mma_mxfp8_e5m2_e4m3(
                        acc[pair * 2 + 1][0],
                        acc[pair * 2 + 1][1],
                        acc[pair * 2 + 1][2],
                        acc[pair * 2 + 1][3],
                        a0,
                        a1,
                        a2,
                        a3,
                        b10,
                        b11
                    );
                }
            }
            __syncthreads();
            stage ^= 1;
        }

        const int mb = mt * kBM;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int gr = mb + warp_m + g_row + sub * 8;
            const bool valid = (gr < M);
            std::uint32_t out_bf[8];
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const __nv_bfloat162 v = __floats2bfloat162_rn(
                    acc[ni][sub * 2 + 0] * alpha,
                    acc[ni][sub * 2 + 1] * alpha
                );
                std::memcpy(&out_bf[ni], &v, sizeof(v));
            }
            const uint4 st0 =
                transpose_4x4_u32(make_uint4(out_bf[0], out_bf[1], out_bf[2], out_bf[3]), q_id);
            const uint4 st1 =
                transpose_4x4_u32(make_uint4(out_bf[4], out_bf[5], out_bf[6], out_bf[7]), q_id);
            if (valid) {
                const std::size_t row_off = static_cast<std::size_t>(gr) * 128U + warp_n;
                *reinterpret_cast<uint4*>(C_bf16 + row_off + q_id * 8) = st0;
                *reinterpret_cast<uint4*>(C_bf16 + row_off + 32 + q_id * 8) = st1;
            }
        }
    }
#else
    (void)A_e5m2;
    (void)d_scale_a;
    (void)Bt_e4m3;
    (void)d_scale_b;
    (void)C_bf16;
    (void)M;
#endif
}

}  // namespace

namespace detail {

void ensure_mxfp8_dx_bwd_carveout(cudaStream_t stream) noexcept {
    static std::once_flag once;
    if (stream_is_capturing(stream)) {
        return;
    }
    std::call_once(once, []() {
        set_dyn_smem_and_carveout(
            reinterpret_cast<const void*>(mxfp8_n128_k384_dx_ln_bwd_kernel<true, true>),
            kK384DynSmemBytes
        );
        set_dyn_smem_and_carveout(
            reinterpret_cast<const void*>(mxfp8_n128_k384_dx_ln_bwd_kernel<false, false>),
            kK384DynSmemBytes
        );
        set_dyn_smem_and_carveout(
            reinterpret_cast<const void*>(mxfp8_n128_k384_dx_bf16_kernel),
            kK384DynSmemBytes
        );
    });
}

}  // namespace detail

void launch_mxfp8_k384_dx_ln_bwd(
    const std::uint8_t* dy_e5m2,
    const float* d_scale_dy,
    const std::uint8_t* wt_e4m3,
    const float* d_scale_w,
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* gamma,
    const float* mean_in,
    const float* rstd_in,
    __nv_bfloat16* d_res,
    float* dgamma_f32,
    float* dbeta_f32,
    float* dbias_prev_f32,
    std::uint8_t* dx_fp8_out,
    const float* d_inv_scale_out,
    std::uint32_t* d_amax_out,
    int rows,
    cudaStream_t stream
) {
    if (rows <= 0) {
        return;
    }
    detail::ensure_mxfp8_dx_bwd_carveout(stream);
    const int m_tiles = (rows + 63) / 64;
    const int max_ctas = detail::query_sm_count();
    const unsigned int grid = static_cast<unsigned int>((m_tiles < max_ctas) ? m_tiles : max_ctas);
    const bool emit_fp8 = (dx_fp8_out != nullptr) && (d_inv_scale_out != nullptr);
    if (emit_fp8) {
        mxfp8_n128_k384_dx_ln_bwd_kernel<true, true>
            <<<grid, 256U, static_cast<std::size_t>(detail::kK384DynSmemBytes), stream>>>(
                dy_e5m2,
                d_scale_dy,
                wt_e4m3,
                d_scale_w,
                x_in,
                gamma,
                mean_in,
                rstd_in,
                d_res,
                dgamma_f32,
                dbeta_f32,
                dbias_prev_f32,
                dx_fp8_out,
                d_inv_scale_out,
                d_amax_out,
                rows
            );
    } else {
        mxfp8_n128_k384_dx_ln_bwd_kernel<false, false>
            <<<grid, 256U, static_cast<std::size_t>(detail::kK384DynSmemBytes), stream>>>(
                dy_e5m2,
                d_scale_dy,
                wt_e4m3,
                d_scale_w,
                x_in,
                gamma,
                mean_in,
                rstd_in,
                d_res,
                dgamma_f32,
                dbeta_f32,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                rows
            );
    }
}

void launch_mxfp8_k384_dx_bf16(
    const std::uint8_t* dy_e5m2,
    const float* d_scale_dy,
    const std::uint8_t* wt_e4m3,
    const float* d_scale_w,
    __nv_bfloat16* dx_bf16,
    int rows,
    cudaStream_t stream
) {
    if (rows <= 0) {
        return;
    }
    detail::ensure_mxfp8_dx_bwd_carveout(stream);
    const int m_tiles = (rows + 63) / 64;
    const int max_ctas = detail::query_sm_count();
    const unsigned int grid = static_cast<unsigned int>((m_tiles < max_ctas) ? m_tiles : max_ctas);
    mxfp8_n128_k384_dx_bf16_kernel<<<
        grid,
        256U,
        static_cast<std::size_t>(detail::kK384DynSmemBytes),
        stream>>>(dy_e5m2, d_scale_dy, wt_e4m3, d_scale_w, dx_bf16, rows);
}

}  // namespace hydra3::kernels
