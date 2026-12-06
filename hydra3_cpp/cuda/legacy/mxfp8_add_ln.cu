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

// Persistent K=128, N=128 MXFP8 GEMM fused with Bias + Residual Add + LayerNorm
// + FP8 E4M3 quantization. Uses 4x2 warps (256 threads, 2 CTAs/SM) with resident
// sB (16 KiB), double-buffered sA (16 KiB), pre-issued res_in loads, and
// zero-SMEM register-transposed BF16 residual read/write.
// Note: `res_in` and `res_out` intentionally omit `__restrict__` so rollout can
// pass in-place `res_in == res_out` safely.
template <bool kSaveStats>
__global__ __launch_bounds__(256, 2) void mxfp8_n128_persist_add_ln_fp8_kernel(
    const std::uint8_t* __restrict__ A,
    const float* __restrict__ d_scale_a,
    const std::uint8_t* __restrict__ B,
    const float* __restrict__ d_scale_b,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* res_in,
    __nv_bfloat16* res_out,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    std::uint8_t* __restrict__ out_fp8,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    const float* __restrict__ d_inv_scale_out,
    std::uint32_t* __restrict__ d_amax_out,
    int M
) {
#if HYDRA3_SM120A_MXFP8
    using detail::cp_async_cg_16;
    using detail::f32x2_to_e4m3x2;
    using detail::kFullMask;
    using detail::kLnEps;
    using detail::ldmatrix_x4;
    using detail::mma_mxfp8_e4m3_e4m3;
    using detail::pack_64b_row_quad;
    using detail::transpose_4x4_u32;

    constexpr int kBM = 64;
    constexpr int kBN = 128;
    constexpr int kBK = 128;

    __shared__ alignas(128) std::uint8_t sB[kBN * kBK];
    __shared__ alignas(128) std::uint8_t sA[2][kBM * kBK];
    __shared__ float sLN[kBM * 4];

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
    const auto sA_base0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(sA[0]));
    const auto sA_base1 = static_cast<std::uint32_t>(__cvta_generic_to_shared(sA[1]));

    const int load_c = tid & 7;
    const int load_r0 = tid >> 3;

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int r = load_r0 + s * 32;
        const int c_swiz = load_c ^ (r & 7);
        cp_async_cg_16(
            sB_base + static_cast<std::uint32_t>(r * kBK + (c_swiz << 4)),
            B + static_cast<std::size_t>(r) * kBK + static_cast<std::size_t>(load_c << 4)
        );
    }

    auto issue_a = [&](int stage, int mt) {
        const std::uint32_t base = (stage == 0) ? sA_base0 : sA_base1;
        const int mb = mt * kBM;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int r = load_r0 + s * 32;
            const int gr = mb + r;
            const int c_swiz = load_c ^ (r & 7);
            if (gr < M) {
                cp_async_cg_16(
                    base + static_cast<std::uint32_t>(r * kBK + (c_swiz << 4)),
                    A + static_cast<std::size_t>(gr) * kBK + static_cast<std::size_t>(load_c << 4)
                );
            } else {
                *reinterpret_cast<uint4*>(sA[stage] + r * kBK + (c_swiz << 4)) =
                    make_uint4(0U, 0U, 0U, 0U);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    issue_a(0, m_worker);

    const int warp_m = (warp >> 1) * 16;
    const int half_n = warp & 1;
    const int warp_n = half_n * 64;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) << 3) + (lane & 7);
    const int b_lane_c = (lane >> 3) & 1;

    const float alpha = (*d_scale_a) * (*d_scale_b);
    const float inv_s = *d_inv_scale_out;
    const int g_row = lane >> 2;
    const int q_id = lane & 3;
    const int g_col = q_id * 2;
    float local_max = 0.0f;

    int stage = 0;
    for (int mt = m_worker; mt < m_tiles; mt += m_stride) {
        const int next_mt = mt + m_stride;
        if (next_mt < m_tiles) {
            issue_a(stage ^ 1, next_mt);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        const int mb = mt * kBM;
        uint4 res_raw[2][2];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int gr = mb + warp_m + g_row + sub * 8;
            const std::size_t row_off = static_cast<std::size_t>(gr) * 128U + warp_n;
            res_raw[sub][0] = (gr < M)
                ? *reinterpret_cast<const uint4*>(res_in + row_off + q_id * 8)
                : make_uint4(0U, 0U, 0U, 0U);
            res_raw[sub][1] = (gr < M)
                ? *reinterpret_cast<const uint4*>(res_in + row_off + 32 + q_id * 8)
                : make_uint4(0U, 0U, 0U, 0U);
        }

        const std::uint32_t cur_sA = (stage == 0) ? sA_base0 : sA_base1;
        float acc[8][4];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[ni][0] = 0.0f;
            acc[ni][1] = 0.0f;
            acc[ni][2] = 0.0f;
            acc[ni][3] = 0.0f;
        }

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
                    sB_base + static_cast<std::uint32_t>(n * kBK + (c << 4))
                );
                mma_mxfp8_e4m3_e4m3(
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
                mma_mxfp8_e4m3_e4m3(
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

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const int gr = mb + r;
            const bool valid = (gr < M);
            const uint4 t0 = transpose_4x4_u32(res_raw[sub][0], q_id);
            const uint4 t1 = transpose_4x4_u32(res_raw[sub][1], q_id);
            const std::uint32_t r_u32[8] = {t0.x, t0.y, t0.z, t0.w, t1.x, t1.y, t1.z, t1.w};
            std::uint32_t out_u32[8];
            float sum = 0.0f;
            float sum2 = 0.0f;
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c = warp_n + ni * 8 + g_col;
                __nv_bfloat162 rv{};
                std::memcpy(&rv, &r_u32[ni], sizeof(rv));
                const float2 rf = __bfloat1622float2(rv);
                float x0 = acc[ni][sub * 2 + 0] * alpha + rf.x;
                float x1 = acc[ni][sub * 2 + 1] * alpha + rf.y;
                if (bias != nullptr) {
                    const float2 bf = __bfloat1622float2(
                        __ldg(reinterpret_cast<const __nv_bfloat162*>(bias + c))
                    );
                    x0 += bf.x;
                    x1 += bf.y;
                }
                acc[ni][sub * 2 + 0] = x0;
                acc[ni][sub * 2 + 1] = x1;
                sum += x0 + x1;
                sum2 += x0 * x0 + x1 * x1;
                const __nv_bfloat162 ov = __floats2bfloat162_rn(x0, x1);
                std::memcpy(&out_u32[ni], &ov, sizeof(ov));
            }
            const uint4 st0 =
                transpose_4x4_u32(make_uint4(out_u32[0], out_u32[1], out_u32[2], out_u32[3]), q_id);
            const uint4 st1 =
                transpose_4x4_u32(make_uint4(out_u32[4], out_u32[5], out_u32[6], out_u32[7]), q_id);
            if (valid && res_out != nullptr) {
                const std::size_t row_off = static_cast<std::size_t>(gr) * 128U + warp_n;
                *reinterpret_cast<uint4*>(res_out + row_off + q_id * 8) = st0;
                *reinterpret_cast<uint4*>(res_out + row_off + 32 + q_id * 8) = st1;
            }
            sum += __shfl_xor_sync(kFullMask, sum, 1);
            sum2 += __shfl_xor_sync(kFullMask, sum2, 1);
            sum += __shfl_xor_sync(kFullMask, sum, 2);
            sum2 += __shfl_xor_sync(kFullMask, sum2, 2);
            if (q_id == 0) {
                sLN[r * 4 + half_n * 2 + 0] = sum;
                sLN[r * 4 + half_n * 2 + 1] = sum2;
            }
        }

        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int r = warp_m + g_row + sub * 8;
            const int gr = mb + r;
            const bool valid = (gr < M);
            const float mean = (sLN[r * 4 + 0] + sLN[r * 4 + 2]) * (1.0f / 128.0f);
            const float var =
                fmaxf((sLN[r * 4 + 1] + sLN[r * 4 + 3]) * (1.0f / 128.0f) - mean * mean, 0.0f);
            const float rstd = rsqrtf(var + kLnEps);
            if constexpr (kSaveStats) {
                if (valid && half_n == 0 && q_id == 0) {
                    mean_out[gr] = mean;
                    rstd_out[gr] = rstd;
                }
            }
            std::uint16_t fp8_p[8];
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c = warp_n + ni * 8 + g_col;
                const float2 gf =
                    __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(gamma + c)));
                const float2 btf =
                    __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(beta + c)));
                const float y0 = (acc[ni][sub * 2 + 0] - mean) * rstd * gf.x + btf.x;
                const float y1 = (acc[ni][sub * 2 + 1] - mean) * rstd * gf.y + btf.y;
                if (valid) {
                    local_max = fmaxf(local_max, fmaxf(fabsf(y0), fabsf(y1)));
                }
                fp8_p[ni] = f32x2_to_e4m3x2(y0 * inv_s, y1 * inv_s);
            }
            const uint4 out_v = pack_64b_row_quad(fp8_p, q_id);
            if (valid) {
                *reinterpret_cast<uint4*>(
                    out_fp8 + static_cast<std::size_t>(gr) * 128U + warp_n + q_id * 16
                ) = out_v;
            }
        }
        stage ^= 1;
    }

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
#else
    (void)A;
    (void)d_scale_a;
    (void)B;
    (void)d_scale_b;
    (void)bias;
    (void)res_in;
    (void)res_out;
    (void)gamma;
    (void)beta;
    (void)out_fp8;
    (void)mean_out;
    (void)rstd_out;
    (void)d_inv_scale_out;
    (void)d_amax_out;
    (void)M;
#endif
}

}  // namespace

namespace detail {

void ensure_mxfp8_add_ln_carveout(cudaStream_t stream) noexcept {
    static std::once_flag once;
    if (stream_is_capturing(stream)) {
        return;
    }
    std::call_once(once, []() {
        set_smem_carveout_100(
            reinterpret_cast<const void*>(mxfp8_n128_persist_add_ln_fp8_kernel<true>)
        );
        set_smem_carveout_100(
            reinterpret_cast<const void*>(mxfp8_n128_persist_add_ln_fp8_kernel<false>)
        );
    });
}

}  // namespace detail

void launch_mxfp8_attn_o_fwd_add_ln_fp8(
    const std::uint8_t* x_fp8,
    const float* d_scale_x,
    const std::uint8_t* w_fp8,
    const float* d_scale_w,
    const __nv_bfloat16* bias,
    const __nv_bfloat16* res_in,
    __nv_bfloat16* res_out,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    std::uint8_t* out_fp8,
    float* mean_out,
    float* rstd_out,
    const float* d_inv_scale_out,
    std::uint32_t* d_amax_out,
    int rows,
    cudaStream_t stream
) {
    if (rows <= 0) {
        return;
    }
    detail::ensure_mxfp8_add_ln_carveout(stream);
    const int m_tiles = (rows + 63) / 64;
    const int max_ctas = detail::query_sm_count() * 2;
    const unsigned int grid = static_cast<unsigned int>((m_tiles < max_ctas) ? m_tiles : max_ctas);
    const bool save_stats = (mean_out != nullptr) && (rstd_out != nullptr);
    if (save_stats) {
        mxfp8_n128_persist_add_ln_fp8_kernel<true><<<grid, 256U, 0U, stream>>>(
            x_fp8,
            d_scale_x,
            w_fp8,
            d_scale_w,
            bias,
            res_in,
            res_out,
            gamma,
            beta,
            out_fp8,
            mean_out,
            rstd_out,
            d_inv_scale_out,
            d_amax_out,
            rows
        );
    } else {
        mxfp8_n128_persist_add_ln_fp8_kernel<false><<<grid, 256U, 0U, stream>>>(
            x_fp8,
            d_scale_x,
            w_fp8,
            d_scale_w,
            bias,
            res_in,
            res_out,
            gamma,
            beta,
            out_fp8,
            nullptr,
            nullptr,
            d_inv_scale_out,
            d_amax_out,
            rows
        );
    }
}

}  // namespace hydra3::kernels
