#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>

#include "detail/mxfp8_common.cuh"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

// Precomputed 256-entry exact-erf dGELU(qi * 0.05) LUT in read-only memory,
// matching `layernorm.cu` bit-for-bit.
[[maybe_unused]] __device__ const float kDgeluI8LutMxfp8[256] = {
    -3.17872131e-09f, -4.33624144e-09f, -5.90008018e-09f, -8.00728503e-09f, -1.08391444e-08f,
    -1.46347895e-08f, -1.97087516e-08f, -2.64735569e-08f, -3.54687095e-08f, -4.73977511e-08f,
    -6.31754975e-08f, -8.39880505e-08f, -1.11368793e-07f, -1.47294312e-07f, -1.94305069e-07f,
    -2.55656712e-07f, -3.35509158e-07f, -4.39162086e-07f, -5.73347240e-07f, -7.46589979e-07f,
    -9.69654948e-07f, -1.25609350e-06f, -1.62291374e-06f, -2.09139766e-06f, -2.68809412e-06f,
    -3.44602098e-06f, -4.40611519e-06f, -5.61897508e-06f, -7.14694600e-06f, -9.06660706e-06f,
    -1.14717244e-05f, -1.44767442e-05f, -1.82209075e-05f, -2.28730764e-05f, -2.86373709e-05f,
    -3.57597233e-05f, -4.45354648e-05f, -5.53180666e-05f, -6.85291619e-05f, -8.46699809e-05f,
    -1.04334330e-04f, -1.28223244e-04f, -1.57161441e-04f, -1.92115680e-04f, -2.34215136e-04f,
    -2.84773847e-04f, -3.45315288e-04f, -4.17599059e-04f, -5.03649661e-04f, -6.05787218e-04f,
    -7.26659994e-04f, -8.69278421e-04f, -1.03705027e-03f, -1.23381652e-03f, -1.46388727e-03f,
    -1.73207700e-03f, -2.04373836e-03f, -2.40479327e-03f, -2.82176035e-03f, -3.30177719e-03f,
    -3.85261591e-03f, -4.48269039e-03f, -5.20105336e-03f, -6.01738114e-03f, -6.94194431e-03f,
    -7.98556169e-03f, -9.15953586e-03f, -1.04755676e-02f, -1.19456472e-02f, -1.35819211e-02f,
    -1.53965307e-02f, -1.74014236e-02f, -1.96081341e-02f, -2.20275336e-02f, -2.46695502e-02f,
    -2.75428570e-02f, -3.06545320e-02f, -3.40096892e-02f, -3.76110859e-02f, -4.14587075e-02f,
    -4.55493368e-02f, -4.98761113e-02f, -5.44280768e-02f, -5.91897440e-02f, -6.41406567e-02f,
    -6.92549820e-02f, -7.45011310e-02f, -7.98414227e-02f, -8.52318011e-02f, -9.06216173e-02f,
    -9.59534883e-02f, -1.01163243e-01f, -1.06179966e-01f, -1.10926151e-01f, -1.15317969e-01f,
    -1.19265657e-01f, -1.22674044e-01f, -1.25443193e-01f, -1.27469192e-01f, -1.28645062e-01f,
    -1.28861793e-01f, -1.28009500e-01f, -1.25978685e-01f, -1.22661583e-01f, -1.17953596e-01f,
    -1.11754773e-01f, -1.03971334e-01f, -9.45171913e-02f, -8.33154706e-02f, -7.02999773e-02f,
    -5.54165996e-02f, -3.86246101e-02f, -1.98978436e-02f, 7.74278261e-04f,  2.33858989e-02f,
    4.79140770e-02f,  7.43183560e-02f,  1.02540567e-01f,  1.32504875e-01f,  1.64118087e-01f,
    1.97270202e-01f,  2.31835227e-01f,  2.67672233e-01f,  3.04626645e-01f,  3.42531752e-01f,
    3.81210408e-01f,  4.20476908e-01f,  4.60138998e-01f,  5.00000000e-01f,  5.39861002e-01f,
    5.79523092e-01f,  6.18789592e-01f,  6.57468248e-01f,  6.95373355e-01f,  7.32327767e-01f,
    7.68164773e-01f,  8.02729798e-01f,  8.35881913e-01f,  8.67495125e-01f,  8.97459433e-01f,
    9.25681644e-01f,  9.52085923e-01f,  9.76614101e-01f,  9.99225722e-01f,  1.01989784e+00f,
    1.03862461e+00f,  1.05541660e+00f,  1.07029998e+00f,  1.08331547e+00f,  1.09451719e+00f,
    1.10397133e+00f,  1.11175477e+00f,  1.11795360e+00f,  1.12266158e+00f,  1.12597869e+00f,
    1.12800950e+00f,  1.12886179e+00f,  1.12864506e+00f,  1.12746919e+00f,  1.12544319e+00f,
    1.12267404e+00f,  1.11926566e+00f,  1.11531797e+00f,  1.11092615e+00f,  1.10617997e+00f,
    1.10116324e+00f,  1.09595349e+00f,  1.09062162e+00f,  1.08523180e+00f,  1.07984142e+00f,
    1.07450113e+00f,  1.06925498e+00f,  1.06414066e+00f,  1.05918974e+00f,  1.05442808e+00f,
    1.04987611e+00f,  1.04554934e+00f,  1.04145871e+00f,  1.03761109e+00f,  1.03400969e+00f,
    1.03065453e+00f,  1.02754286e+00f,  1.02466955e+00f,  1.02202753e+00f,  1.01960813e+00f,
    1.01740142e+00f,  1.01539653e+00f,  1.01358192e+00f,  1.01194565e+00f,  1.01047557e+00f,
    1.00915954e+00f,  1.00798556e+00f,  1.00694194e+00f,  1.00601738e+00f,  1.00520105e+00f,
    1.00448269e+00f,  1.00385262e+00f,  1.00330178e+00f,  1.00282176e+00f,  1.00240479e+00f,
    1.00204374e+00f,  1.00173208e+00f,  1.00146389e+00f,  1.00123382e+00f,  1.00103705e+00f,
    1.00086928e+00f,  1.00072666e+00f,  1.00060579e+00f,  1.00050365e+00f,  1.00041760e+00f,
    1.00034532e+00f,  1.00028477e+00f,  1.00023422e+00f,  1.00019212e+00f,  1.00015716e+00f,
    1.00012822e+00f,  1.00010433e+00f,  1.00008467e+00f,  1.00006853e+00f,  1.00005532e+00f,
    1.00004454e+00f,  1.00003576e+00f,  1.00002864e+00f,  1.00002287e+00f,  1.00001822e+00f,
    1.00001448e+00f,  1.00001147e+00f,  1.00000907e+00f,  1.00000715e+00f,  1.00000562e+00f,
    1.00000441e+00f,  1.00000345e+00f,  1.00000269e+00f,  1.00000209e+00f,  1.00000162e+00f,
    1.00000126e+00f,  1.00000097e+00f,  1.00000075e+00f,  1.00000057e+00f,  1.00000044e+00f,
    1.00000034e+00f,  1.00000026e+00f,  1.00000019e+00f,  1.00000015e+00f,  1.00000011e+00f,
    1.00000008e+00f,  1.00000006e+00f,  1.00000005e+00f,  1.00000004e+00f,  1.00000003e+00f,
    1.00000002e+00f,  1.00000001e+00f,  1.00000001e+00f,  1.00000001e+00f,  1.00000001e+00f,
    1.00000000e+00f,
};

enum class Mxfp8EpiMode {
    BiasFp8,
    BiasGeluFp8,
    BiasGeluFp8I8,
    DgeluI8BgradE5m2,
};

// Persistent K=128 MXFP8 GEMM (BM=128, BN=128, BK=128, 256 threads = 8 warps).
// Holds sB (16 KiB) resident for the entire CTA lifetime and double-buffers
// sA[2] (32 KiB) via cp.async so epilogue work overlaps the next M-tile load.
template <Mxfp8EpiMode kMode>
__global__ __launch_bounds__(256, 2) void mxfp8_k128_persistent_kernel(
    const std::uint8_t* __restrict__ A,
    const float* __restrict__ d_scale_a,
    const std::uint8_t* __restrict__ B,
    const float* __restrict__ d_scale_b,
    const __nv_bfloat16* __restrict__ bias,
    const std::int8_t* __restrict__ pre_i8_in,
    std::uint8_t* __restrict__ out_fp8,
    std::int8_t* __restrict__ pre_i8_out,
    float* __restrict__ dbias_f32,
    const float* __restrict__ d_inv_scale_out,
    std::uint32_t* __restrict__ d_amax_out,
    int M,
    int N
) {
#if HYDRA3_SM120A_MXFP8
    using detail::cp_async_cg_16;
    using detail::f32x2_to_e4m3x2;
    using detail::f32x2_to_e5m2x2;
    using detail::fast_gelu_pair_bf16x2;
    using detail::kFullMask;
    using detail::ldmatrix_x4;
    using detail::mma_mxfp8_e4m3_e4m3;
    using detail::mma_mxfp8_e5m2_e4m3;
    using detail::pack_64b_row_quad;
    using detail::quant_pre_gelu_i8x2;
    using detail::unpack_64b_row_quad;

    constexpr int kBM = 128;
    constexpr int kBN = 128;
    constexpr int kBK = 128;

    __shared__ alignas(128) std::uint8_t sB[kBN * kBK];
    __shared__ alignas(128) std::uint8_t sA[2][kBM * kBK];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_block = static_cast<int>(blockIdx.x) * kBN;
    const int m_worker = static_cast<int>(blockIdx.y);
    const int m_stride = static_cast<int>(gridDim.y);
    const int m_tiles = (M + kBM - 1) / kBM;

    const auto sB_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(sB));
    const auto sA_base0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(sA[0]));
    const auto sA_base1 = static_cast<std::uint32_t>(__cvta_generic_to_shared(sA[1]));

    const int load_c = tid & 7;
    const int load_r0 = tid >> 3;

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int r = load_r0 + s * 32;
        const int c_swiz = load_c ^ (r & 7);
        const std::uint32_t dst_b = sB_base + static_cast<std::uint32_t>(r * kBK + (c_swiz << 4));
        cp_async_cg_16(
            dst_b,
            B + static_cast<std::size_t>(n_block + r) * kBK + static_cast<std::size_t>(load_c << 4)
        );
    }

    auto issue_a = [&](int stage, int mt) {
        const std::uint32_t base = (stage == 0) ? sA_base0 : sA_base1;
        const int mb = mt * kBM;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = load_r0 + s * 32;
            const int gr = mb + r;
            const int c_swiz = load_c ^ (r & 7);
            const std::uint32_t dst_a = base + static_cast<std::uint32_t>(r * kBK + (c_swiz << 4));
            if (gr < M) {
                cp_async_cg_16(
                    dst_a,
                    A + static_cast<std::size_t>(gr) * kBK + static_cast<std::size_t>(load_c << 4)
                );
            } else {
                *reinterpret_cast<uint4*>(sA[stage] + r * kBK + (c_swiz << 4)) =
                    make_uint4(0U, 0U, 0U, 0U);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (m_worker < m_tiles) {
        issue_a(0, m_worker);
    } else {
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    const int warp_m = (warp >> 1) * 32;
    const int warp_n = (warp & 1) * 64;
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

    float b_lo[8]{};
    float b_hi[8]{};
    if constexpr (kMode != Mxfp8EpiMode::DgeluI8BgradE5m2) {
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int nc = n_block + warp_n + ni * 8 + g_col;
            const __nv_bfloat162 bv = __ldg(reinterpret_cast<const __nv_bfloat162*>(bias + nc));
            const float2 bf = __bfloat1622float2(bv);
            b_lo[ni] = bf.x;
            b_hi[ni] = bf.y;
        }
    }

    float db_lo[8]{};
    float db_hi[8]{};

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

        const std::uint32_t cur_sA_base = (stage == 0) ? sA_base0 : sA_base1;

        float acc[2][8][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                acc[mi][ni][0] = 0.0f;
                acc[mi][ni][1] = 0.0f;
                acc[mi][ni][2] = 0.0f;
                acc[mi][ni][3] = 0.0f;
            }
        }

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_chunk = ks * 2;
            std::uint32_t a_reg[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r = warp_m + mi * 16 + a_lane_r;
                const int c = (k_chunk + a_lane_c) ^ (r & 7);
                const std::uint32_t addr =
                    cur_sA_base + static_cast<std::uint32_t>(r * kBK + (c << 4));
                ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], addr);
            }
            std::uint32_t b_reg[8][2];
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int n = warp_n + pair * 16 + b_lane_r;
                const int c = (k_chunk + b_lane_c) ^ (n & 7);
                const std::uint32_t addr = sB_base + static_cast<std::uint32_t>(n * kBK + (c << 4));
                ldmatrix_x4(
                    b_reg[pair * 2 + 0][0],
                    b_reg[pair * 2 + 0][1],
                    b_reg[pair * 2 + 1][0],
                    b_reg[pair * 2 + 1][1],
                    addr
                );
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    if constexpr (kMode == Mxfp8EpiMode::DgeluI8BgradE5m2) {
                        mma_mxfp8_e5m2_e4m3(
                            acc[mi][ni][0],
                            acc[mi][ni][1],
                            acc[mi][ni][2],
                            acc[mi][ni][3],
                            a_reg[mi][0],
                            a_reg[mi][1],
                            a_reg[mi][2],
                            a_reg[mi][3],
                            b_reg[ni][0],
                            b_reg[ni][1]
                        );
                    } else {
                        mma_mxfp8_e4m3_e4m3(
                            acc[mi][ni][0],
                            acc[mi][ni][1],
                            acc[mi][ni][2],
                            acc[mi][ni][3],
                            a_reg[mi][0],
                            a_reg[mi][1],
                            a_reg[mi][2],
                            a_reg[mi][3],
                            b_reg[ni][0],
                            b_reg[ni][1]
                        );
                    }
                }
            }
        }

        const int m_block = mt * kBM;
        uint4 qv_pre[2][2];
        if constexpr (kMode == Mxfp8EpiMode::DgeluI8BgradE5m2) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int gr = m_block + warp_m + mi * 16 + g_row + sub * 8;
                    const std::size_t off =
                        static_cast<std::size_t>(gr) * static_cast<std::size_t>(N) +
                        static_cast<std::size_t>(n_block + warp_n + q_id * 16);
                    qv_pre[mi][sub] = (gr < M)
                        ? __ldcs(reinterpret_cast<const uint4*>(pre_i8_in + off))
                        : make_uint4(0U, 0U, 0U, 0U);
                }
            }
        }

#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int gr = m_block + warp_m + mi * 16 + g_row + sub * 8;
                const bool valid = (gr < M);
                const std::size_t row_col_off =
                    static_cast<std::size_t>(gr) * static_cast<std::size_t>(N) +
                    static_cast<std::size_t>(n_block + warp_n + q_id * 16);

                std::uint16_t fp8_p[8];
                std::uint16_t i8_p[8];
                if constexpr (kMode == Mxfp8EpiMode::DgeluI8BgradE5m2) {
                    unpack_64b_row_quad(qv_pre[mi][sub], q_id, i8_p);
                }

#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    float x0 = acc[mi][ni][sub * 2 + 0] * alpha;
                    float x1 = acc[mi][ni][sub * 2 + 1] * alpha;
                    if constexpr (kMode == Mxfp8EpiMode::BiasFp8) {
                        x0 += b_lo[ni];
                        x1 += b_hi[ni];
                        if (valid) {
                            local_max = fmaxf(local_max, fmaxf(fabsf(x0), fabsf(x1)));
                        }
                        fp8_p[ni] = f32x2_to_e4m3x2(x0 * inv_s, x1 * inv_s);
                    } else if constexpr (
                        kMode == Mxfp8EpiMode::BiasGeluFp8 || kMode == Mxfp8EpiMode::BiasGeluFp8I8
                    ) {
                        const float p0 = x0 + b_lo[ni];
                        const float p1 = x1 + b_hi[ni];
                        if constexpr (kMode == Mxfp8EpiMode::BiasGeluFp8I8) {
                            i8_p[ni] = quant_pre_gelu_i8x2(p0, p1);
                        }
                        const float2 y = fast_gelu_pair_bf16x2(p0, p1);
                        if (valid) {
                            local_max = fmaxf(local_max, fmaxf(fabsf(y.x), fabsf(y.y)));
                        }
                        fp8_p[ni] = f32x2_to_e4m3x2(y.x * inv_s, y.y * inv_s);
                    } else {
                        const int qi0 =
                            static_cast<int>(static_cast<std::int8_t>(i8_p[ni] & 0xFFU));
                        const int qi1 = static_cast<int>(static_cast<std::int8_t>(i8_p[ni] >> 8U));
                        const float g0 = valid ? (x0 * __ldg(&kDgeluI8LutMxfp8[qi0 + 128])) : 0.0f;
                        const float g1 = valid ? (x1 * __ldg(&kDgeluI8LutMxfp8[qi1 + 128])) : 0.0f;
                        db_lo[ni] += g0;
                        db_hi[ni] += g1;
                        local_max = fmaxf(local_max, fmaxf(fabsf(g0), fabsf(g1)));
                        fp8_p[ni] = f32x2_to_e5m2x2(g0 * inv_s, g1 * inv_s);
                    }
                }

                const uint4 out_v = pack_64b_row_quad(fp8_p, q_id);
                if (valid) {
                    *reinterpret_cast<uint4*>(out_fp8 + row_col_off) = out_v;
                }
                if constexpr (kMode == Mxfp8EpiMode::BiasGeluFp8I8) {
                    const uint4 i8_v = pack_64b_row_quad(i8_p, q_id);
                    if (valid) {
                        __stcs(reinterpret_cast<uint4*>(pre_i8_out + row_col_off), i8_v);
                    }
                }
            }
        }
        __syncthreads();
        stage ^= 1;
    }

    if constexpr (kMode == Mxfp8EpiMode::DgeluI8BgradE5m2) {
        if (dbias_f32 != nullptr) {
            auto* s_db = reinterpret_cast<float*>(sA[0]);
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                float lo = db_lo[ni];
                float hi = db_hi[ni];
                lo += __shfl_xor_sync(kFullMask, lo, 4);
                hi += __shfl_xor_sync(kFullMask, hi, 4);
                lo += __shfl_xor_sync(kFullMask, lo, 8);
                hi += __shfl_xor_sync(kFullMask, hi, 8);
                lo += __shfl_xor_sync(kFullMask, lo, 16);
                hi += __shfl_xor_sync(kFullMask, hi, 16);
                if (g_row == 0) {
                    const int c = warp_n + ni * 8 + g_col;
                    s_db[(warp >> 1) * kBN + c] = lo;
                    s_db[(warp >> 1) * kBN + c + 1] = hi;
                }
            }
            __syncthreads();
            if (tid < kBN) {
                const float sum =
                    s_db[tid] + s_db[kBN + tid] + s_db[2 * kBN + tid] + s_db[3 * kBN + tid];
                if (sum != 0.0f) {
                    atomicAdd(&dbias_f32[n_block + tid], sum);
                }
            }
        }
    }

    if (d_amax_out != nullptr) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(kFullMask, local_max, off));
        }
        auto* s_am = reinterpret_cast<float*>(sA[1]);
        if (lane == 0) {
            s_am[warp] = local_max;
        }
        __syncthreads();
        if (tid == 0) {
            float cm = s_am[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                cm = fmaxf(cm, s_am[w]);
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
    (void)pre_i8_in;
    (void)out_fp8;
    (void)pre_i8_out;
    (void)dbias_f32;
    (void)d_inv_scale_out;
    (void)d_amax_out;
    (void)M;
    (void)N;
#endif
}

}  // namespace

namespace detail {

void ensure_mxfp8_k128_carveout(cudaStream_t stream) noexcept {
    static std::once_flag once;
    if (stream_is_capturing(stream)) {
        return;
    }
    std::call_once(once, []() {
        set_smem_carveout_100(
            reinterpret_cast<const void*>(mxfp8_k128_persistent_kernel<Mxfp8EpiMode::BiasFp8>)
        );
        set_smem_carveout_100(
            reinterpret_cast<const void*>(mxfp8_k128_persistent_kernel<Mxfp8EpiMode::BiasGeluFp8>)
        );
        set_smem_carveout_100(
            reinterpret_cast<const void*>(mxfp8_k128_persistent_kernel<Mxfp8EpiMode::BiasGeluFp8I8>)
        );
        set_smem_carveout_100(
            reinterpret_cast<const void*>(
                mxfp8_k128_persistent_kernel<Mxfp8EpiMode::DgeluI8BgradE5m2>
            )
        );
    });
}

}  // namespace detail

void launch_mxfp8_qkv_fwd_fp8(
    const std::uint8_t* x_fp8,
    const float* d_scale_x,
    const std::uint8_t* w_fp8,
    const float* d_scale_w,
    const __nv_bfloat16* bias,
    std::uint8_t* out_fp8,
    const float* d_inv_scale_out,
    std::uint32_t* d_amax_out,
    int rows,
    cudaStream_t stream
) {
    if (rows <= 0) {
        return;
    }
    detail::ensure_mxfp8_k128_carveout(stream);
    constexpr int kN = 384;
    constexpr int kNTiles = kN / 128;
    const int m_tiles = (rows + 127) / 128;
    const int max_workers = (detail::query_sm_count() * 2) / kNTiles;
    const int workers = (m_tiles < max_workers) ? m_tiles : ((max_workers > 0) ? max_workers : 1);
    const dim3 grid(static_cast<unsigned int>(kNTiles), static_cast<unsigned int>(workers));
    mxfp8_k128_persistent_kernel<Mxfp8EpiMode::BiasFp8><<<grid, 256U, 0U, stream>>>(
        x_fp8,
        d_scale_x,
        w_fp8,
        d_scale_w,
        bias,
        nullptr,
        out_fp8,
        nullptr,
        nullptr,
        d_inv_scale_out,
        d_amax_out,
        rows,
        kN
    );
}

void launch_mxfp8_ff0_fwd_gelu_fp8(
    const std::uint8_t* x_fp8,
    const float* d_scale_x,
    const std::uint8_t* w_fp8,
    const float* d_scale_w,
    const __nv_bfloat16* bias,
    std::uint8_t* out_fp8,
    std::int8_t* pre_i8_out,
    const float* d_inv_scale_out,
    std::uint32_t* d_amax_out,
    int rows,
    int ff,
    cudaStream_t stream
) {
    if (rows <= 0 || ff <= 0) {
        return;
    }
    detail::ensure_mxfp8_k128_carveout(stream);
    const int n_tiles = ff / 128;
    const int m_tiles = (rows + 127) / 128;
    const int max_workers = (detail::query_sm_count() * 2) / n_tiles;
    const int workers = (m_tiles < max_workers) ? m_tiles : ((max_workers > 0) ? max_workers : 1);
    const dim3 grid(static_cast<unsigned int>(n_tiles), static_cast<unsigned int>(workers));
    if (pre_i8_out != nullptr) {
        mxfp8_k128_persistent_kernel<Mxfp8EpiMode::BiasGeluFp8I8><<<grid, 256U, 0U, stream>>>(
            x_fp8,
            d_scale_x,
            w_fp8,
            d_scale_w,
            bias,
            nullptr,
            out_fp8,
            pre_i8_out,
            nullptr,
            d_inv_scale_out,
            d_amax_out,
            rows,
            ff
        );
    } else {
        mxfp8_k128_persistent_kernel<Mxfp8EpiMode::BiasGeluFp8><<<grid, 256U, 0U, stream>>>(
            x_fp8,
            d_scale_x,
            w_fp8,
            d_scale_w,
            bias,
            nullptr,
            out_fp8,
            nullptr,
            nullptr,
            d_inv_scale_out,
            d_amax_out,
            rows,
            ff
        );
    }
}

void launch_mxfp8_ff1_dx_dgelu_bgrad_e5m2(
    const std::uint8_t* dy_e5m2,
    const float* d_scale_dy,
    const std::uint8_t* wt_e4m3,
    const float* d_scale_w,
    const std::int8_t* pre_i8_in,
    std::uint8_t* dz_e5m2,
    float* dbias_f32,
    const float* d_inv_scale_out,
    std::uint32_t* d_amax_out,
    int rows,
    int ff,
    cudaStream_t stream
) {
    if (rows <= 0 || ff <= 0) {
        return;
    }
    detail::ensure_mxfp8_k128_carveout(stream);
    const int n_tiles = ff / 128;
    const int m_tiles = (rows + 127) / 128;
    const int max_workers = (detail::query_sm_count() * 2) / n_tiles;
    const int workers = (m_tiles < max_workers) ? m_tiles : ((max_workers > 0) ? max_workers : 1);
    const dim3 grid(static_cast<unsigned int>(n_tiles), static_cast<unsigned int>(workers));
    mxfp8_k128_persistent_kernel<Mxfp8EpiMode::DgeluI8BgradE5m2><<<grid, 256U, 0U, stream>>>(
        dy_e5m2,
        d_scale_dy,
        wt_e4m3,
        d_scale_w,
        nullptr,
        pre_i8_in,
        dz_e5m2,
        nullptr,
        dbias_f32,
        d_inv_scale_out,
        d_amax_out,
        rows,
        ff
    );
}

}  // namespace hydra3::kernels
