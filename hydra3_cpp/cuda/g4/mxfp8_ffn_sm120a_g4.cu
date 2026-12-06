#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

#include "detail/mxfp8_common.cuh"
#include "detail/pdl.cuh"
#include "hydra3/kernels/g4/mxfp8_ffn_g4.cuh"
#include "hydra3/kernels/mxfp8_ffn_sm120a.cuh"

namespace hydra3::kernels {

namespace {

inline constexpr int kWsTileM = 128, kWsTileN = 128, kWsTileK = 64;
inline constexpr int kWsStages = 4, kWsPreStages = 2;
inline constexpr std::uint32_t kWsStageBytesA = static_cast<std::uint32_t>(kWsTileM * kWsTileK);
inline constexpr std::uint32_t kWsStageBytesB = static_cast<std::uint32_t>(kWsTileN * kWsTileK);
inline constexpr std::uint32_t kWsStageBytesPre = static_cast<std::uint32_t>(kWsTileM * kWsTileN);
inline constexpr std::uint32_t kWsTxBytesAB = kWsStageBytesA + kWsStageBytesB;
inline constexpr std::size_t kWsPreOff = static_cast<std::size_t>(kWsStages) * kWsTxBytesAB;
inline constexpr std::size_t kWsDxG4LutOff =
    kWsPreOff + static_cast<std::size_t>(kWsPreStages) * kWsStageBytesPre + 256U;
inline constexpr int kWsDxG4SmemBytes = static_cast<int>(kWsDxG4LutOff) + 1024;

static_assert(kWsPreOff == 65536U);
static_assert(kWsDxG4LutOff == 98560U);
static_assert(kWsDxG4SmemBytes == 99584);
static_assert(kWsDxG4SmemBytes <= 101376);

struct WsDxG4Args {
    const float* d_scale_dy;
    const float* d_scale_w;
    std::uint8_t* out_e5m2;
    float* dbias_f32;
    const float* d_inv_scale_out;
    std::uint32_t* d_amax_out;
    int m, n, k;
};

// Exact-erf dGELU(qi * 0.05) 256-entry LUT loaded once per CTA into SMEM s_lut.
[[maybe_unused]] __device__ const float kDgeluI8LutG4[256] = {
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

#if HYDRA3_SM120A_MXFP8

__device__ __forceinline__ bool elect_one_ws() {
    std::uint32_t pred = 0U;
    asm volatile("{ .reg .pred p_out; elect.sync _|p_out, 0xFFFFFFFF; selp.b32 %0, 1, 0, p_out; }\n"
                 : "=r"(pred));
    return pred != 0U;
}

__device__ __forceinline__ void mbar_expect_tx_ws(std::uint32_t a, std::uint32_t b) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                 :
                 : "r"(a), "r"(b)
                 : "memory");
}

__device__ __forceinline__ void mbar_arrive_ws(std::uint32_t a) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" : : "r"(a) : "memory");
}

__device__ __forceinline__ void mbar_wait_ws(std::uint32_t a, std::uint32_t ph) {
    asm volatile(
        "{ .reg .pred p; WAIT_WS_G4_%=: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
        "p, [%0], %1; @!p bra WAIT_WS_G4_%=; }\n"
        :
        : "r"(a), "r"(ph)
        : "memory"
    );
}

__device__ __forceinline__ void tma_2d_ws(
    std::uint32_t sm,
    const CUtensorMap* tm,
    std::int32_t c0,
    std::int32_t c1,
    std::uint32_t mb
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :
        : "r"(sm), "l"(tm), "r"(c0), "r"(c1), "r"(mb)
        : "memory"
    );
}

template <int kN, bool kInit>
__device__ __forceinline__ void mbar_pairs_ws(std::uint32_t f0, std::uint32_t e0) {
#pragma unroll
    for (int s = 0; s < kN; ++s) {
        const auto off = static_cast<std::uint32_t>(s) * 8U;
        if constexpr (kInit) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" : : "r"(f0 + off) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 8;\n" : : "r"(e0 + off) : "memory");
        } else {
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" : : "r"(f0 + off) : "memory");
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" : : "r"(e0 + off) : "memory");
        }
    }
}

__device__ __forceinline__ void mma_e5m2_pair(
    float (&acc)[2][8][4],
    int pair,
    const std::uint32_t (&a_reg)[2][4],
    uint4 b
) {
    using detail::mma_mxfp8_e5m2_e4m3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        auto& c = acc[mi][pair * 2 + 0];
        auto& d = acc[mi][pair * 2 + 1];
        const auto& a = a_reg[mi];
        mma_mxfp8_e5m2_e4m3(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b.x, b.y);
        mma_mxfp8_e5m2_e4m3(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b.z, b.w);
    }
}

__device__ __forceinline__ void reduce_warp_db_pair(float& lo, float& hi) {
#pragma unroll
    for (int off = 4; off <= 16; off <<= 1) {
        lo += __shfl_xor_sync(detail::kFullMask, lo, off);
        hi += __shfl_xor_sync(detail::kFullMask, hi, off);
    }
}

__device__ __forceinline__ void flush_db_pair(
    float* dbias_f32,
    int col,
    float lo,
    float hi,
    bool aligned8
) {
    if (lo == 0.0f && hi == 0.0f) {
        return;
    }
    if (aligned8) {
        detail::red_global_add_v2_f32(&dbias_f32[col], lo, hi);
    } else {
        if (lo != 0.0f) {
            atomicAdd(&dbias_f32[col], lo);
        }
        if (hi != 0.0f) {
            atomicAdd(&dbias_f32[col + 1], hi);
        }
    }
}

__device__ __forceinline__ void reduce_amax_warps8(
    float local_max,
    std::uint8_t* smem,
    int tid,
    std::uint32_t* d_am
) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(detail::kFullMask, local_max, off));
    }
    asm volatile("bar.sync 2, 256;\n" ::: "memory");
    auto* s_am = reinterpret_cast<float*>(smem + 4096U);
    if ((tid & 31) == 0) {
        s_am[tid >> 5] = local_max;
    }
    asm volatile("bar.sync 2, 256;\n" ::: "memory");
    if (tid == 0) {
        float cm = s_am[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            cm = fmaxf(cm, s_am[w]);
        }
        if (isfinite(cm)) {
            const std::uint32_t u = __float_as_uint(cm);
            if (u > *d_am) {
                atomicMax(d_am, u);
            }
        }
    }
}

#endif  // HYDRA3_SM120A_MXFP8

// G4-tuned sm_120a warp-specialized 288T (1 TMA + 8 MMA warps) 4-stage A/B +
// 2-stage 128B-swizzled sPre fused FF2 dX + dGELU + bgrad + FP8 E5M2 kernel.
// Uses pre-transposed w_e4m3_t ([ff, width]) with ldmatrix_x4 (zero MT1616
// transpose tax), vectorized LDS.128 sPre loads + unpack_64b_row_quad,
// SMEM exact-erf dGELU LUT (zero SFU stall), and red.global.v2.f32.add bgrad.
template <bool kFullM>
__global__ __launch_bounds__(288, 1) void mxfp8_ffn_ws288_ff2_dx_g4_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_pre,
    WsDxG4Args p
) {
#if HYDRA3_SM120A_MXFP8
    extern __shared__ __align__(1024) std::uint8_t smem[];
    const auto sA0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));
    const std::uint32_t sB0 = sA0 + static_cast<std::uint32_t>(kWsStages) * kWsStageBytesA;
    const std::uint32_t sPre0 = sA0 + static_cast<std::uint32_t>(kWsPreOff);
    const std::uint32_t full0 = sPre0 + static_cast<std::uint32_t>(kWsPreStages) * kWsStageBytesPre;
    const std::uint32_t empty0 = full0 + static_cast<std::uint32_t>(kWsStages) * 8U;
    const std::uint32_t pre_full0 = empty0 + static_cast<std::uint32_t>(kWsStages) * 8U;
    const std::uint32_t pre_empty0 = pre_full0 + static_cast<std::uint32_t>(kWsPreStages) * 8U;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const float init_alpha = (tid < 256) ? ((*p.d_scale_dy) * (*p.d_scale_w)) : 0.0f;
    auto* s_lut = reinterpret_cast<float*>(smem + kWsDxG4LutOff);
    if (tid < 256) {
        s_lut[tid] = __ldg(&kDgeluI8LutG4[tid]) * init_alpha;
    }
    if (warp == 0 && elect_one_ws()) {
        mbar_pairs_ws<kWsStages, true>(full0, empty0);
        mbar_pairs_ws<kWsPreStages, true>(pre_full0, pre_empty0);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("prefetch.tensormap [%0];\n" : : "l"(&tma_a) : "memory");
        asm volatile("prefetch.tensormap [%0];\n" : : "l"(&tma_b) : "memory");
        asm volatile("prefetch.tensormap [%0];\n" : : "l"(&tma_pre) : "memory");
    }
    __syncthreads();
    detail::pdl_wait();

    const int k_tiles = p.k / kWsTileK;
    const int m_tiles = (p.m + kWsTileM - 1) / kWsTileM;
    const int total_tiles = m_tiles * (p.n / kWsTileN);
    const int bid = static_cast<int>(blockIdx.x), gdim = static_cast<int>(gridDim.x);
    const int t_start = (bid * total_tiles) / gdim;
    const int t_end = ((bid + 1) * total_tiles) / gdim;

    if (warp == 8) {
        if (elect_one_ws()) {
            int pslot = 0, pre_idx = 0;
            for (int t = t_start; t < t_end; ++t) {
                const int nt = t / m_tiles, mt = t - nt * m_tiles;
                const auto m_row = static_cast<std::int32_t>(mt * kWsTileM);
                const auto n_col = static_cast<std::int32_t>(nt * kWsTileN);
                const auto ps_u = static_cast<std::uint32_t>(pre_idx % kWsPreStages);
                const auto pe_ph = static_cast<std::uint32_t>(((pre_idx / kWsPreStages) & 1) ^ 1);
                if (pre_idx >= kWsPreStages) {
                    mbar_wait_ws(pre_empty0 + ps_u * 8U, pe_ph);
                }
                const std::uint32_t pfm = pre_full0 + ps_u * 8U;
                mbar_expect_tx_ws(pfm, kWsStageBytesPre);
                tma_2d_ws(sPre0 + ps_u * kWsStageBytesPre, &tma_pre, n_col, m_row, pfm);
                ++pre_idx;
                for (int kt = 0; kt < k_tiles; ++kt) {
                    const auto su = static_cast<std::uint32_t>(pslot % kWsStages);
                    const auto e_ph = static_cast<std::uint32_t>(((pslot / kWsStages) & 1) ^ 1);
                    if (pslot >= kWsStages) {
                        mbar_wait_ws(empty0 + su * 8U, e_ph);
                    }
                    const std::uint32_t fm = full0 + su * 8U;
                    const auto kc = static_cast<std::int32_t>(kt * kWsTileK);
                    mbar_expect_tx_ws(fm, kWsTxBytesAB);
                    tma_2d_ws(sA0 + su * kWsStageBytesA, &tma_a, kc, m_row, fm);
                    tma_2d_ws(sB0 + su * kWsStageBytesB, &tma_b, kc, n_col, fm);
                    ++pslot;
                }
            }
        }
        detail::pdl_trigger();
    } else {
        const int warp_m = (warp >> 1) * 32, warp_n = (warp & 1) * 64;
        const int a_lr = lane & 15, a_lc = lane >> 4;
        const int b_lr = ((lane >> 4) << 3) + (lane & 7), b_lc = (lane >> 3) & 1;
        const int g_row = lane >> 2, q_id = lane & 3, g_col = q_id * 2;
        const int pre_ch = (warp_n >> 4) + q_id;
        const bool db_aligned8 = (p.dbias_f32 != nullptr) &&
            ((reinterpret_cast<std::uintptr_t>(p.dbias_f32) & 7U) == 0U);
        const float inv_s = *p.d_inv_scale_out;
        float local_max = 0.0f;
        float db_lo[8]{}, db_hi[8]{};
        int cur_nt = -1, cslot = 0, pre_idx = 0;

        for (int t = t_start; t < t_end; ++t) {
            const int nt = t / m_tiles, mt = t - nt * m_tiles;
            const int m_row = mt * kWsTileM, n_col = nt * kWsTileN;
            if (p.dbias_f32 != nullptr && cur_nt >= 0 && nt != cur_nt) {
                const int prev_n_col = cur_nt * kWsTileN;
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    float lo = db_lo[ni], hi = db_hi[ni];
                    reduce_warp_db_pair(lo, hi);
                    if (g_row == 0) {
                        const int c = prev_n_col + warp_n + ni * 8 + g_col;
                        flush_db_pair(p.dbias_f32, c, lo, hi, db_aligned8);
                    }
                    db_lo[ni] = 0.0f;
                    db_hi[ni] = 0.0f;
                }
            }
            cur_nt = nt;
            float acc[2][8][4]{};

            for (int kt = 0; kt < k_tiles; ++kt) {
                const auto su = static_cast<std::uint32_t>(cslot % kWsStages);
                const auto f_ph = static_cast<std::uint32_t>((cslot / kWsStages) & 1);
                ++cslot;
                mbar_wait_ws(full0 + su * 8U, f_ph);
                const std::uint32_t cur_sA = sA0 + su * kWsStageBytesA;
                const std::uint32_t cur_sB = sB0 + su * kWsStageBytesB;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int kc = ks * 2;
                    std::uint32_t a_reg[2][4];
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int r = warp_m + mi * 16 + a_lr;
                        const int c_sw = (kc + a_lc) ^ ((r >> 1) & 3);
                        const auto a_addr =
                            cur_sA + static_cast<std::uint32_t>(r * kWsTileK + (c_sw << 4));
                        auto& ar = a_reg[mi];
                        detail::ldmatrix_x4(ar[0], ar[1], ar[2], ar[3], a_addr);
                    }
#pragma unroll
                    for (int pair = 0; pair < 4; ++pair) {
                        const int nr = warp_n + pair * 16 + b_lr;
                        const int c_sw = (kc + b_lc) ^ ((nr >> 1) & 3);
                        std::uint32_t b00 = 0U, b01 = 0U, b10 = 0U, b11 = 0U;
                        const auto b_addr =
                            cur_sB + static_cast<std::uint32_t>(nr * kWsTileK + (c_sw << 4));
                        detail::ldmatrix_x4(b00, b01, b10, b11, b_addr);
                        mma_e5m2_pair(acc, pair, a_reg, make_uint4(b00, b01, b10, b11));
                    }
                }
                if (elect_one_ws()) {
                    mbar_arrive_ws(empty0 + su * 8U);
                }
            }

            const auto ps_u = static_cast<std::uint32_t>(pre_idx % kWsPreStages);
            const auto pf_ph = static_cast<std::uint32_t>((pre_idx / kWsPreStages) & 1);
            ++pre_idx;
            mbar_wait_ws(pre_full0 + ps_u * 8U, pf_ph);
            if (t + 1 == t_end) {
                detail::pdl_trigger();
            }
            const std::uint8_t* cur_sPre =
                smem + kWsPreOff + static_cast<std::size_t>(ps_u) * kWsStageBytesPre;

#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int lr = warp_m + mi * 16 + g_row + sub * 8;
                    const int gr = m_row + lr;
                    const bool valid = kFullM || (gr < p.m);
                    const std::size_t off =
                        static_cast<std::size_t>(gr) * static_cast<std::size_t>(p.n) +
                        static_cast<std::size_t>(n_col + warp_n + q_id * 16);
                    const int sw_ch = pre_ch ^ (lr & 7);
                    const uint4 pre_v = *reinterpret_cast<const uint4*>(
                        cur_sPre + static_cast<std::size_t>(lr * kWsTileN + (sw_ch << 4))
                    );
                    std::uint16_t pre_p[8], fp8_p[8];
                    detail::unpack_64b_row_quad(pre_v, q_id, pre_p);
#pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const int qi0 =
                            static_cast<int>(static_cast<std::int8_t>(pre_p[ni] & 0xFFU));
                        const int qi1 = static_cast<int>(static_cast<std::int8_t>(pre_p[ni] >> 8U));
                        const float g0 =
                            valid ? (acc[mi][ni][sub * 2 + 0] * s_lut[qi0 + 128]) : 0.0f;
                        const float g1 =
                            valid ? (acc[mi][ni][sub * 2 + 1] * s_lut[qi1 + 128]) : 0.0f;
                        db_lo[ni] += g0;
                        db_hi[ni] += g1;
                        local_max = fmaxf(local_max, fmaxf(fabsf(g0), fabsf(g1)));
                        fp8_p[ni] = detail::f32x2_to_e5m2x2(g0 * inv_s, g1 * inv_s);
                    }
                    const uint4 out_v = detail::pack_64b_row_quad(fp8_p, q_id);
                    if (valid) {
                        asm volatile("st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};\n"
                                     :
                                     : "l"(p.out_e5m2 + off),
                                       "r"(out_v.x),
                                       "r"(out_v.y),
                                       "r"(out_v.z),
                                       "r"(out_v.w)
                                     : "memory");
                    }
                }
            }
            if (elect_one_ws()) {
                mbar_arrive_ws(pre_empty0 + ps_u * 8U);
            }
        }

        if (p.dbias_f32 != nullptr && cur_nt >= 0) {
            constexpr int kHalfN = kWsTileN / 2;
            const int final_n_col = cur_nt * kWsTileN;
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
            auto* s_db2 = reinterpret_cast<float2*>(smem);
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                float lo = db_lo[ni], hi = db_hi[ni];
                reduce_warp_db_pair(lo, hi);
                if (g_row == 0) {
                    const int pair_c = (warp_n >> 1) + ni * 4 + q_id;
                    s_db2[(warp >> 1) * kHalfN + pair_c] = make_float2(lo, hi);
                }
            }
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
            if (tid < kHalfN) {
                const float2 v0 = s_db2[tid], v1 = s_db2[kHalfN + tid];
                const float2 v2 = s_db2[2 * kHalfN + tid], v3 = s_db2[3 * kHalfN + tid];
                flush_db_pair(
                    p.dbias_f32,
                    final_n_col + tid * 2,
                    v0.x + v1.x + v2.x + v3.x,
                    v0.y + v1.y + v2.y + v3.y,
                    db_aligned8
                );
            }
        }
        if (p.d_amax_out != nullptr) {
            reduce_amax_warps8(local_max, smem, tid, p.d_amax_out);
        }
    }
    __syncthreads();
    if (warp == 0 && elect_one_ws()) {
        mbar_pairs_ws<kWsStages, false>(full0, empty0);
        mbar_pairs_ws<kWsPreStages, false>(pre_full0, pre_empty0);
    }
#else
    (void)tma_a;
    (void)tma_b;
    (void)tma_pre;
    (void)p;
#ifdef __CUDA_ARCH__
    __trap();
#endif
#endif
}

bool encode_tma_u8(CUtensorMap& map, const void* ptr, int inner, int outer, bool is_pre) noexcept {
    if (ptr == nullptr || (reinterpret_cast<std::uintptr_t>(ptr) & 15U) != 0U || inner <= 0 ||
        outer <= 0 || (inner & 15) != 0) {
        return false;
    }
    const cuuint64_t gd[2] = {static_cast<std::uint64_t>(inner), static_cast<std::uint64_t>(outer)};
    const cuuint64_t gs[1] = {static_cast<std::uint64_t>(inner)};
    const cuuint32_t bd[2] = {is_pre ? 128U : 64U, 128U};
    const cuuint32_t es[2] = {1U, 1U};
    return cuTensorMapEncodeTiled(
               &map,
               CU_TENSOR_MAP_DATA_TYPE_UINT8,
               2U,
               const_cast<void*>(ptr),
               gd,
               gs,
               bd,
               es,
               CU_TENSOR_MAP_INTERLEAVE_NONE,
               is_pre ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B,
               is_pre ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
           ) == CUDA_SUCCESS;
}

void ensure_sm120a_ffn_g4_attrs(cudaStream_t stream) noexcept {
    static std::once_flag once;
    std::call_once(once, [stream]() {
        const bool capturing = detail::stream_is_capturing(stream);
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        const bool swapped =
            capturing && (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
        (void)cuInit(0U);
        auto reg = [](auto k) {
            detail::set_dyn_smem_and_carveout(reinterpret_cast<const void*>(k), kWsDxG4SmemBytes);
        };
        reg(mxfp8_ffn_ws288_ff2_dx_g4_kernel<true>);
        reg(mxfp8_ffn_ws288_ff2_dx_g4_kernel<false>);
        if (swapped) {
            (void)cudaThreadExchangeStreamCaptureMode(&mode);
        }
    });
}

}  // namespace

void launch_mxfp8_ff2_dx_dgelu_bgrad_e5m2_sm120a_g4(
    const Mxfp8FfnDxG4Params& p,
    cudaStream_t stream
) {
    if (p.m <= 0) {
        return;
    }
    const char* const op = "launch_mxfp8_ff2_dx_dgelu_bgrad_e5m2_sm120a_g4";
    if (!sm120a_ffn_fused_available()) {
        throw std::runtime_error(std::string(op) + " requires compute capability 12.0");
    }
    if (p.k < kWsTileK || (p.k % kWsTileK) != 0 || p.n < kWsTileN || (p.n % kWsTileN) != 0) {
        throw std::invalid_argument(std::string(op) + ": width%64!=0 or ff%128!=0");
    }
    if (p.d_scale_dy == nullptr || p.d_scale_w == nullptr || p.d_inv_scale_out == nullptr ||
        p.out_e5m2 == nullptr || (reinterpret_cast<std::uintptr_t>(p.out_e5m2) & 15U) != 0U) {
        throw std::invalid_argument(std::string(op) + ": bad pointer/alignment");
    }
    ensure_sm120a_ffn_g4_attrs(stream);
    CUtensorMap ta{}, tb{}, tp{};
    if (!encode_tma_u8(ta, p.dy_e5m2, p.k, p.m, false) ||
        !encode_tma_u8(tb, p.w_e4m3_t, p.k, p.n, false) ||
        !encode_tma_u8(tp, p.pre_i8, p.n, p.m, true)) {
        throw std::invalid_argument(std::string(op) + ": TMA descriptor failed");
    }
    const int total_tiles = ((p.m + kWsTileM - 1) / kWsTileM) * (p.n / kWsTileN);
    const unsigned int grid =
        static_cast<unsigned int>(std::min(detail::query_sm_count(), total_tiles));
    const WsDxG4Args args{
        p.d_scale_dy,
        p.d_scale_w,
        p.out_e5m2,
        p.dbias_f32,
        p.d_inv_scale_out,
        p.d_amax_out,
        p.m,
        p.n,
        p.k
    };
    cudaLaunchAttribute attr{};
    const cudaLaunchConfig_t cfg = detail::launch_config_pdl(
        dim3(grid),
        dim3(288U),
        static_cast<std::size_t>(kWsDxG4SmemBytes),
        stream,
        attr,
        true
    );
    auto* fn = ((p.m % kWsTileM) == 0) ? mxfp8_ffn_ws288_ff2_dx_g4_kernel<true>
                                       : mxfp8_ffn_ws288_ff2_dx_g4_kernel<false>;
    (void)cudaLaunchKernelEx(&cfg, fn, ta, tb, tp, args);
}

}  // namespace hydra3::kernels
