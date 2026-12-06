#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

#include "detail/mxfp8_common.cuh"
#include "hydra3/kernels/mxfp8_ffn_sm120a.cuh"

namespace hydra3::kernels {

namespace {

inline constexpr int kWsTileM = 128;
inline constexpr int kWsTileN = 128;
inline constexpr int kWsTileK = 64;
inline constexpr int kWsStages = 4;
inline constexpr int kWsPreStages = 2;
inline constexpr std::uint32_t kWsStageBytesA = static_cast<std::uint32_t>(kWsTileM * kWsTileK);
inline constexpr std::uint32_t kWsStageBytesB = static_cast<std::uint32_t>(kWsTileN * kWsTileK);
inline constexpr std::uint32_t kWsStageBytesPre = static_cast<std::uint32_t>(kWsTileM * kWsTileN);
inline constexpr std::uint32_t kWsTxBytesAB = kWsStageBytesA + kWsStageBytesB;
inline constexpr int kWsFwdSmemBytes = kWsStages * static_cast<int>(kWsTxBytesAB) + 128;
inline constexpr std::size_t kWsDxLutOff = static_cast<std::size_t>(kWsStages) * kWsTxBytesAB +
    static_cast<std::size_t>(kWsPreStages) * kWsStageBytesPre + 256U;
inline constexpr int kWsDxSmemBytes = static_cast<int>(kWsDxLutOff) + 1024;

static_assert(kWsFwdSmemBytes == 65664);
static_assert(kWsDxLutOff == 98560U);
static_assert(kWsDxSmemBytes == 99584);
static_assert(kWsDxSmemBytes <= 101376);

struct WsFfnArgs {
    const float* d_scale_a;
    const float* d_scale_b;
    const __nv_bfloat16* bias;
    std::uint8_t* out_fp8;
    std::int8_t* pre_i8_out;
    float* dbias_f32;
    const float* d_inv_scale_out;
    std::uint32_t* d_amax_out;
    int m;
    int n;
    int k;
};

// Exact-erf dGELU(qi * 0.05) 256-entry LUT matching mxfp8_k128.cu & elementwise_bwd.cu bit-for-bit.
// Loaded once per CTA into SMEM s_lut (zero constant-cache replay on divergent warp indices).
[[maybe_unused]] __device__ const float kDgeluI8LutSm120a[256] = {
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

struct WsRing {
    std::uint32_t sA0;
    std::uint32_t sB0;
    std::uint32_t full0;
    std::uint32_t empty0;
};

__device__ __forceinline__ bool elect_one_ws() {
    std::uint32_t pred = 0U;
    asm volatile("{ .reg .pred p_out; elect.sync _|p_out, 0xFFFFFFFF; selp.b32 %0, 1, 0, p_out; }\n"
                 : "=r"(pred));
    return pred != 0U;
}

__device__ __forceinline__ void mbar_init_ws(std::uint32_t a, std::uint32_t c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" : : "r"(a), "r"(c) : "memory");
}

__device__ __forceinline__ void mbar_inval_ws(std::uint32_t a) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" : : "r"(a) : "memory");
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
        "{ .reg .pred p; WAIT_WS_%=: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], "
        "%1; @!p bra WAIT_WS_%=; }\n"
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

__device__ __forceinline__ void st_global_cg_u4(void* dst, uint4 v) {
    asm volatile("st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void zero_acc_2x8(float (&acc)[2][8][4]) {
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
}

__device__ __forceinline__ void load_a_2x4(
    std::uint32_t (&a_reg)[2][4],
    std::uint32_t cur_sA,
    int warp_m,
    int lr,
    int lc,
    int kc
) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r = warp_m + mi * 16 + lr;
        const int c_sw = (kc + lc) ^ ((r >> 1) & 3);
        const std::uint32_t addr = cur_sA + static_cast<std::uint32_t>(r * kWsTileK + (c_sw << 4));
        detail::ldmatrix_x4(a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], addr);
    }
}

template <bool kE5M2>
__device__ __forceinline__ void mma_pair_2x2(
    float (&acc)[2][8][4],
    int pair,
    const std::uint32_t (&a_reg)[2][4],
    uint4 b
) {
    using detail::mma_mxfp8_e4m3_e4m3;
    using detail::mma_mxfp8_e5m2_e4m3;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        auto& c = acc[mi][pair * 2 + 0];
        auto& d = acc[mi][pair * 2 + 1];
        const auto& a = a_reg[mi];
        if constexpr (kE5M2) {
            mma_mxfp8_e5m2_e4m3(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b.x, b.y);
            mma_mxfp8_e5m2_e4m3(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b.z, b.w);
        } else {
            mma_mxfp8_e4m3_e4m3(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b.x, b.y);
            mma_mxfp8_e4m3_e4m3(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b.z, b.w);
        }
    }
}

__device__ __forceinline__ WsRing make_ring_ws(std::uint8_t* smem, std::uint32_t full0) {
    return WsRing{
        static_cast<std::uint32_t>(__cvta_generic_to_shared(smem)),
        static_cast<std::uint32_t>(
            __cvta_generic_to_shared(smem + static_cast<std::size_t>(kWsStages) * kWsStageBytesA)
        ),
        full0,
        full0 + static_cast<std::uint32_t>(kWsStages) * 8U,
    };
}

template <int kN>
__device__ __forceinline__ void init_mbar_pairs_ws(std::uint32_t f0, std::uint32_t e0) {
#pragma unroll
    for (int s = 0; s < kN; ++s) {
        mbar_init_ws(f0 + static_cast<std::uint32_t>(s) * 8U, 1U);
        mbar_init_ws(e0 + static_cast<std::uint32_t>(s) * 8U, 8U);
    }
}

template <int kN>
__device__ __forceinline__ void inval_mbar_pairs_ws(std::uint32_t f0, std::uint32_t e0) {
#pragma unroll
    for (int s = 0; s < kN; ++s) {
        mbar_inval_ws(f0 + static_cast<std::uint32_t>(s) * 8U);
        mbar_inval_ws(e0 + static_cast<std::uint32_t>(s) * 8U);
    }
}

template <bool kBTrans>
__device__ __forceinline__ void produce_ab_tile_ws(
    int& pslot,
    int k_tiles,
    const WsRing& ring,
    const CUtensorMap* tma_a,
    const CUtensorMap* tma_b,
    std::int32_t m_row,
    std::int32_t n_col
) {
    for (int kt = 0; kt < k_tiles; ++kt) {
        const auto su = static_cast<std::uint32_t>(pslot % kWsStages);
        const auto e_ph = static_cast<std::uint32_t>(((pslot / kWsStages) & 1) ^ 1);
        if (pslot >= kWsStages) {
            mbar_wait_ws(ring.empty0 + su * 8U, e_ph);
        }
        const std::uint32_t fm = ring.full0 + su * 8U;
        const auto kc = static_cast<std::int32_t>(kt * kWsTileK);
        mbar_expect_tx_ws(fm, kWsTxBytesAB);
        tma_2d_ws(ring.sA0 + su * kWsStageBytesA, tma_a, kc, m_row, fm);
        if constexpr (kBTrans) {
            tma_2d_ws(ring.sB0 + su * kWsStageBytesB, tma_b, n_col, kc, fm);
        } else {
            tma_2d_ws(ring.sB0 + su * kWsStageBytesB, tma_b, kc, n_col, fm);
        }
        ++pslot;
    }
}

__device__ __forceinline__ void reduce_warp_db_pair(float& lo, float& hi) {
#pragma unroll
    for (int off = 4; off <= 16; off <<= 1) {
        lo += __shfl_xor_sync(detail::kFullMask, lo, off);
        hi += __shfl_xor_sync(detail::kFullMask, hi, off);
    }
}

__device__ __forceinline__ void reduce_amax_warps8(
    float local_max,
    std::uint8_t* smem,
    int tid,
    int warp,
    int lane,
    std::uint32_t* d_am
) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(detail::kFullMask, local_max, off));
    }
    asm volatile("bar.sync 2, 256;\n" ::: "memory");
    auto* s_am = reinterpret_cast<float*>(smem + 4096U);
    if (lane == 0) {
        s_am[warp] = local_max;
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

// Warp-specialized 288T (1 TMA + 8 MMA warps) 4-stage TMA + QMMA.SF.16832.F32
// fused FF0 forward: Bias + GELU -> FP8 E4M3 + optional pre_i8 + delayed amax.
template <bool kSavePreI8>
__global__ __launch_bounds__(288, 1) void mxfp8_ffn_ws288_fwd_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    WsFfnArgs p
) {
#if HYDRA3_SM120A_MXFP8
    extern __shared__ __align__(1024) std::uint8_t smem[];
    const auto full0 = static_cast<std::uint32_t>(
        __cvta_generic_to_shared(smem + static_cast<std::size_t>(kWsStages) * kWsTxBytesAB)
    );
    const WsRing ring = make_ring_ws(smem, full0);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (warp == 0 && elect_one_ws()) {
        init_mbar_pairs_ws<kWsStages>(ring.full0, ring.empty0);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("prefetch.tensormap [%0];\n" : : "l"(&tma_a) : "memory");
        asm volatile("prefetch.tensormap [%0];\n" : : "l"(&tma_b) : "memory");
    }
    __syncthreads();

    const int k_tiles = p.k / kWsTileK;
    const int m_tiles = (p.m + kWsTileM - 1) / kWsTileM;
    const int n_tiles = p.n / kWsTileN;
    const int total_tiles = m_tiles * n_tiles;
    const int bid = static_cast<int>(blockIdx.x);
    const int gdim = static_cast<int>(gridDim.x);
    const int t_start = (bid * total_tiles) / gdim;
    const int t_end = ((bid + 1) * total_tiles) / gdim;

    if (warp == 8) {
        if (elect_one_ws()) {
            int pslot = 0;
            for (int t = t_start; t < t_end; ++t) {
                const int nt = t / m_tiles;
                const int mt = t - nt * m_tiles;
                const std::int32_t mr = mt * kWsTileM, nc = nt * kWsTileN;
                produce_ab_tile_ws<false>(pslot, k_tiles, ring, &tma_a, &tma_b, mr, nc);
            }
        }
    } else {
        const int warp_m = (warp >> 1) * 32;
        const int warp_n = (warp & 1) * 64;
        const int a_lr = lane & 15, a_lc = lane >> 4;
        const int b_lr = ((lane >> 4) << 3) + (lane & 7), b_lc = (lane >> 3) & 1;
        const int g_row = lane >> 2, q_id = lane & 3, g_col = q_id * 2;
        const float alpha = (*p.d_scale_a) * (*p.d_scale_b);
        const float inv_s = *p.d_inv_scale_out;
        float local_max = 0.0f;
        float b_lo[8]{}, b_hi[8]{};
        int cur_nt = -1;
        int cslot = 0;

        for (int t = t_start; t < t_end; ++t) {
            const int nt = t / m_tiles;
            const int mt = t - nt * m_tiles;
            const int m_row = mt * kWsTileM, n_col = nt * kWsTileN;
            if (nt != cur_nt) {
                if (p.bias != nullptr) {
#pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const int nc = n_col + warp_n + ni * 8 + g_col;
                        const float2 bf = __bfloat1622float2(
                            __ldg(reinterpret_cast<const __nv_bfloat162*>(p.bias + nc))
                        );
                        b_lo[ni] = bf.x;
                        b_hi[ni] = bf.y;
                    }
                }
                cur_nt = nt;
            }
            float acc[2][8][4];
            zero_acc_2x8(acc);

            for (int kt = 0; kt < k_tiles; ++kt) {
                const auto su = static_cast<std::uint32_t>(cslot % kWsStages);
                const auto f_ph = static_cast<std::uint32_t>((cslot / kWsStages) & 1);
                ++cslot;
                mbar_wait_ws(ring.full0 + su * 8U, f_ph);
                const std::uint32_t cur_sA = ring.sA0 + su * kWsStageBytesA;
                const std::uint32_t cur_sB = ring.sB0 + su * kWsStageBytesB;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int kc = ks * 2;
                    std::uint32_t a_reg[2][4];
                    load_a_2x4(a_reg, cur_sA, warp_m, a_lr, a_lc, kc);
#pragma unroll
                    for (int pair = 0; pair < 4; ++pair) {
                        const int nr = warp_n + pair * 16 + b_lr;
                        const int c_sw = (kc + b_lc) ^ ((nr >> 1) & 3);
                        std::uint32_t b00 = 0U, b01 = 0U, b10 = 0U, b11 = 0U;
                        const auto b_addr =
                            cur_sB + static_cast<std::uint32_t>(nr * kWsTileK + (c_sw << 4));
                        detail::ldmatrix_x4(b00, b01, b10, b11, b_addr);
                        mma_pair_2x2<false>(acc, pair, a_reg, make_uint4(b00, b01, b10, b11));
                    }
                }
                if (elect_one_ws()) {
                    mbar_arrive_ws(ring.empty0 + su * 8U);
                }
            }

#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int gr = m_row + warp_m + mi * 16 + g_row + sub * 8;
                    const bool valid = (gr < p.m);
                    const std::size_t off =
                        static_cast<std::size_t>(gr) * static_cast<std::size_t>(p.n) +
                        static_cast<std::size_t>(n_col + warp_n + q_id * 16);
                    std::uint16_t fp8_p[8], i8_p[8];
#pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const float p0 = acc[mi][ni][sub * 2 + 0] * alpha + b_lo[ni];
                        const float p1 = acc[mi][ni][sub * 2 + 1] * alpha + b_hi[ni];
                        if constexpr (kSavePreI8) {
                            i8_p[ni] = detail::quant_pre_gelu_i8x2(p0, p1);
                        }
                        const float2 y = detail::fast_gelu_pair_bf16x2(p0, p1);
                        if (valid) {
                            local_max = fmaxf(local_max, fmaxf(fabsf(y.x), fabsf(y.y)));
                        }
                        fp8_p[ni] = detail::f32x2_to_e4m3x2(y.x * inv_s, y.y * inv_s);
                    }
                    const uint4 out_v = detail::pack_64b_row_quad(fp8_p, q_id);
                    if (valid) {
                        st_global_cg_u4(p.out_fp8 + off, out_v);
                    }
                    if constexpr (kSavePreI8) {
                        const uint4 i8_v = detail::pack_64b_row_quad(i8_p, q_id);
                        if (valid) {
                            __stcs(reinterpret_cast<uint4*>(p.pre_i8_out + off), i8_v);
                        }
                    }
                }
            }
        }
        if (p.d_amax_out != nullptr) {
            reduce_amax_warps8(local_max, smem, tid, warp, lane, p.d_amax_out);
        }
    }
    __syncthreads();
    if (warp == 0 && elect_one_ws()) {
        inval_mbar_pairs_ws<kWsStages>(ring.full0, ring.empty0);
    }
#else
    (void)tma_a;
    (void)tma_b;
    (void)p;
#ifdef __CUDA_ARCH__
    __trap();
#endif
#endif
}

// Warp-specialized 288T (1 TMA + 8 MMA warps) 4-stage A/B + 2-stage 128B-swizzled
// TMA-prefetched sPre (96.25 KiB <= 99 KiB) fused FF2_dx + dGELU_i8(256-LUT) +
// bgrad + FP8 E5M2 + delayed amax. Zero weight-transpose via ldmatrix.m16n16.x2.trans.b8.
__global__ __launch_bounds__(288, 1) void mxfp8_ffn_ws288_ff2_dx_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const __grid_constant__ CUtensorMap tma_pre,
    WsFfnArgs p
) {
#if HYDRA3_SM120A_MXFP8
    extern __shared__ __align__(1024) std::uint8_t smem[];
    const std::size_t pre_off = static_cast<std::size_t>(kWsStages) * kWsTxBytesAB;
    const auto sPre0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem + pre_off));
    const std::uint32_t full0 = sPre0 + static_cast<std::uint32_t>(kWsPreStages) * kWsStageBytesPre;
    const WsRing ring = make_ring_ws(smem, full0);
    const std::uint32_t pre_full0 = ring.empty0 + static_cast<std::uint32_t>(kWsStages) * 8U;
    const std::uint32_t pre_empty0 = pre_full0 + static_cast<std::uint32_t>(kWsPreStages) * 8U;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto* s_lut = reinterpret_cast<float*>(smem + kWsDxLutOff);
    if (tid < 256) {
        s_lut[tid] = __ldg(&kDgeluI8LutSm120a[tid]);
    }
    if (warp == 0 && elect_one_ws()) {
        init_mbar_pairs_ws<kWsStages>(ring.full0, ring.empty0);
        init_mbar_pairs_ws<kWsPreStages>(pre_full0, pre_empty0);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("prefetch.tensormap [%0];\n" : : "l"(&tma_a) : "memory");
        asm volatile("prefetch.tensormap [%0];\n" : : "l"(&tma_b) : "memory");
        asm volatile("prefetch.tensormap [%0];\n" : : "l"(&tma_pre) : "memory");
    }
    __syncthreads();

    const int k_tiles = p.k / kWsTileK;
    const int m_tiles = (p.m + kWsTileM - 1) / kWsTileM;
    const int n_tiles = p.n / kWsTileN;
    const int total_tiles = m_tiles * n_tiles;
    const int bid = static_cast<int>(blockIdx.x);
    const int gdim = static_cast<int>(gridDim.x);
    const int t_start = (bid * total_tiles) / gdim;
    const int t_end = ((bid + 1) * total_tiles) / gdim;

    if (warp == 8) {
        if (elect_one_ws()) {
            int pslot = 0, pre_idx = 0;
            for (int t = t_start; t < t_end; ++t) {
                const int nt = t / m_tiles;
                const int mt = t - nt * m_tiles;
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
                produce_ab_tile_ws<true>(pslot, k_tiles, ring, &tma_a, &tma_b, m_row, n_col);
            }
        }
    } else {
        const int warp_m = (warp >> 1) * 32;
        const int warp_n = (warp & 1) * 64;
        const int warp_n_ch = (warp & 1) * 4;
        const int a_lr = lane & 15, a_lc = lane >> 4;
        const int g_row = lane >> 2, q_id = lane & 3, g_col = q_id * 2;
        const float alpha = (*p.d_scale_a) * (*p.d_scale_b);
        const float inv_s = *p.d_inv_scale_out;
        float local_max = 0.0f;
        float db_lo[8]{}, db_hi[8]{};
        int cur_nt = -1;
        int cslot = 0, pre_idx = 0;

        for (int t = t_start; t < t_end; ++t) {
            const int nt = t / m_tiles;
            const int mt = t - nt * m_tiles;
            const int m_row = mt * kWsTileM;
            const int n_col = nt * kWsTileN;
            if (p.dbias_f32 != nullptr && cur_nt >= 0 && nt != cur_nt) {
                const int prev_n_col = cur_nt * kWsTileN;
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    float lo = db_lo[ni], hi = db_hi[ni];
                    reduce_warp_db_pair(lo, hi);
                    if (g_row == 0) {
                        const int c = prev_n_col + warp_n + ni * 8 + g_col;
                        if (lo != 0.0f) {
                            atomicAdd(&p.dbias_f32[c], lo);
                        }
                        if (hi != 0.0f) {
                            atomicAdd(&p.dbias_f32[c + 1], hi);
                        }
                    }
                    db_lo[ni] = 0.0f;
                    db_hi[ni] = 0.0f;
                }
            }
            cur_nt = nt;
            float acc[2][8][4];
            zero_acc_2x8(acc);

            for (int kt = 0; kt < k_tiles; ++kt) {
                const auto su = static_cast<std::uint32_t>(cslot % kWsStages);
                const auto f_ph = static_cast<std::uint32_t>((cslot / kWsStages) & 1);
                ++cslot;
                mbar_wait_ws(ring.full0 + su * 8U, f_ph);
                const std::uint32_t cur_sA = ring.sA0 + su * kWsStageBytesA;
                const std::uint32_t cur_sB = ring.sB0 + su * kWsStageBytesB;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    std::uint32_t a_reg[2][4];
                    load_a_2x4(a_reg, cur_sA, warp_m, a_lr, a_lc, ks * 2);
                    const int k_row = ks * 32 + lane;
                    const int b_row_off = k_row * kWsTileN;
                    const int b_swiz = k_row & 7;
#pragma unroll
                    for (int pair = 0; pair < 4; ++pair) {
                        const int ch_sw = (warp_n_ch + pair) ^ b_swiz;
                        std::uint32_t b0 = 0U, b1 = 0U, b2 = 0U, b3 = 0U;
                        const auto b_addr =
                            cur_sB + static_cast<std::uint32_t>(b_row_off + (ch_sw << 4));
                        detail::ldmatrix_m16n16_x2_trans_b8(b0, b1, b2, b3, b_addr);
                        mma_pair_2x2<true>(acc, pair, a_reg, make_uint4(b0, b2, b1, b3));
                    }
                }
                if (elect_one_ws()) {
                    mbar_arrive_ws(ring.empty0 + su * 8U);
                }
            }

            const auto ps_u = static_cast<std::uint32_t>(pre_idx % kWsPreStages);
            const auto pf_ph = static_cast<std::uint32_t>((pre_idx / kWsPreStages) & 1);
            ++pre_idx;
            mbar_wait_ws(pre_full0 + ps_u * 8U, pf_ph);
            const std::uint8_t* cur_sPre =
                smem + pre_off + static_cast<std::size_t>(ps_u) * kWsStageBytesPre;

#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int lr = warp_m + mi * 16 + g_row + sub * 8;
                    const int gr = m_row + lr;
                    const bool valid = (gr < p.m);
                    const std::size_t off =
                        static_cast<std::size_t>(gr) * static_cast<std::size_t>(p.n) +
                        static_cast<std::size_t>(n_col + warp_n + q_id * 16);
                    const int r_sw = lr & 7;
                    std::uint16_t fp8_p[8];
#pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const int lc = warp_n + ni * 8 + g_col;
                        const int sw_c = (((lc >> 4) ^ r_sw) << 4) | (lc & 15);
                        const auto pre_pair = *reinterpret_cast<const std::uint16_t*>(
                            cur_sPre + static_cast<std::size_t>(lr * kWsTileN + sw_c)
                        );
                        const int qi0 =
                            static_cast<int>(static_cast<std::int8_t>(pre_pair & 0xFFU));
                        const int qi1 = static_cast<int>(static_cast<std::int8_t>(pre_pair >> 8U));
                        const float g0 =
                            valid ? (acc[mi][ni][sub * 2 + 0] * alpha * s_lut[qi0 + 128]) : 0.0f;
                        const float g1 =
                            valid ? (acc[mi][ni][sub * 2 + 1] * alpha * s_lut[qi1 + 128]) : 0.0f;
                        db_lo[ni] += g0;
                        db_hi[ni] += g1;
                        local_max = fmaxf(local_max, fmaxf(fabsf(g0), fabsf(g1)));
                        fp8_p[ni] = detail::f32x2_to_e5m2x2(g0 * inv_s, g1 * inv_s);
                    }
                    const uint4 out_v = detail::pack_64b_row_quad(fp8_p, q_id);
                    if (valid) {
                        st_global_cg_u4(p.out_fp8 + off, out_v);
                    }
                }
            }
            if (elect_one_ws()) {
                mbar_arrive_ws(pre_empty0 + ps_u * 8U);
            }
        }

        if (p.dbias_f32 != nullptr && cur_nt >= 0) {
            const int final_n_col = cur_nt * kWsTileN;
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
            auto* s_db = reinterpret_cast<float*>(smem);
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                float lo = db_lo[ni], hi = db_hi[ni];
                reduce_warp_db_pair(lo, hi);
                if (g_row == 0) {
                    const int c = warp_n + ni * 8 + g_col;
                    s_db[(warp >> 1) * kWsTileN + c] = lo;
                    s_db[(warp >> 1) * kWsTileN + c + 1] = hi;
                }
            }
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
            if (tid < kWsTileN) {
                const float sum = s_db[tid] + s_db[kWsTileN + tid] + s_db[2 * kWsTileN + tid] +
                    s_db[3 * kWsTileN + tid];
                if (sum != 0.0f) {
                    atomicAdd(&p.dbias_f32[final_n_col + tid], sum);
                }
            }
        }
        if (p.d_amax_out != nullptr) {
            reduce_amax_warps8(local_max, smem, tid, warp, lane, p.d_amax_out);
        }
    }
    __syncthreads();
    if (warp == 0 && elect_one_ws()) {
        inval_mbar_pairs_ws<kWsStages>(ring.full0, ring.empty0);
        inval_mbar_pairs_ws<kWsPreStages>(pre_full0, pre_empty0);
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

bool encode_tma_u8(
    CUtensorMap& map,
    const void* ptr,
    int inner,
    int outer,
    cuuint32_t bi,
    cuuint32_t bo,
    bool sw128,
    bool l2_promo
) noexcept {
    if (ptr == nullptr || (reinterpret_cast<std::uintptr_t>(ptr) & 15U) != 0U || inner <= 0 ||
        outer <= 0 || (inner & 15) != 0) {
        return false;
    }
    const cuuint64_t gd[2] = {static_cast<std::uint64_t>(inner), static_cast<std::uint64_t>(outer)};
    const cuuint64_t gs[1] = {static_cast<std::uint64_t>(inner)};
    const cuuint32_t bd[2] = {bi, bo};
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
               sw128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B,
               l2_promo ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
           ) == CUDA_SUCCESS;
}

void ensure_sm120a_ffn_attrs(cudaStream_t stream) noexcept {
    static std::once_flag once;
    if (detail::stream_is_capturing(stream)) {
        return;
    }
    std::call_once(once, []() {
        (void)cuInit(0U);
        auto cfg = [](const void* fn, int b) {
            detail::set_dyn_smem_and_carveout(fn, b);
        };
        cfg(reinterpret_cast<const void*>(mxfp8_ffn_ws288_fwd_kernel<true>), kWsFwdSmemBytes);
        cfg(reinterpret_cast<const void*>(mxfp8_ffn_ws288_fwd_kernel<false>), kWsFwdSmemBytes);
        cfg(reinterpret_cast<const void*>(mxfp8_ffn_ws288_ff2_dx_kernel), kWsDxSmemBytes);
    });
}

void validate_ffn_launch(const WsFfnArgs& a, const char* op) {
    if (!sm120a_ffn_fused_available()) {
        throw std::runtime_error(std::string(op) + " requires compute capability 12.0");
    }
    if (a.k < kWsTileK || (a.k % kWsTileK) != 0 || a.n < kWsTileN || (a.n % kWsTileN) != 0) {
        throw std::invalid_argument(std::string(op) + ": width%64!=0 or ff%128!=0");
    }
    if (a.d_scale_a == nullptr || a.d_scale_b == nullptr || a.d_inv_scale_out == nullptr ||
        a.out_fp8 == nullptr || (reinterpret_cast<std::uintptr_t>(a.out_fp8) & 15U) != 0U ||
        (a.pre_i8_out != nullptr && (reinterpret_cast<std::uintptr_t>(a.pre_i8_out) & 15U) != 0U)) {
        throw std::invalid_argument(std::string(op) + ": bad pointer/alignment");
    }
}

unsigned int compute_ws_grid(int m, int n) noexcept {
    const int total_tiles = ((m + kWsTileM - 1) / kWsTileM) * (n / kWsTileN);
    return static_cast<unsigned int>(std::min(detail::query_sm_count(), total_tiles));
}

}  // namespace

bool sm120a_ffn_fused_available() noexcept {
    static int cached = -1;
    if (cached >= 0) {
        return cached != 0;
    }
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
        cached = (major == 12 && minor == 0) ? 1 : 0;
        if (cached != 0) {
            ensure_sm120a_ffn_attrs(nullptr);
        }
        return cached != 0;
    }
    return false;
}

bool sm120a_ffn_fused_supported(int rows, int width, int ff) noexcept {
    return rows > 0 && width >= kWsTileK && (width % kWsTileK) == 0 && ff >= kWsTileN &&
        (ff % kWsTileN) == 0 && sm120a_ffn_fused_available();
}

void prepare_mxfp8_ffn_sm120a_kernels() noexcept {
    if (sm120a_ffn_fused_available()) {
        (void)detail::query_sm_count();
        ensure_sm120a_ffn_attrs(nullptr);
    }
}

void launch_mxfp8_ff0_fwd_gelu_fp8_sm120a(
    const std::uint8_t* x,
    const float* sx,
    const std::uint8_t* w,
    const float* sw,
    const __nv_bfloat16* b,
    std::uint8_t* y,
    std::int8_t* pi8,
    const float* inv,
    std::uint32_t* am,
    int m,
    int k,
    int n,
    cudaStream_t stream
) {
    if (m <= 0) {
        return;
    }
    const char* op = "launch_mxfp8_ff0_fwd_gelu_fp8_sm120a";
    const WsFfnArgs a{sx, sw, b, y, pi8, nullptr, inv, am, m, n, k};
    validate_ffn_launch(a, op);
    ensure_sm120a_ffn_attrs(stream);
    CUtensorMap ta{}, tb{};
    if (!encode_tma_u8(ta, x, k, m, 64U, 128U, false, true) ||
        !encode_tma_u8(tb, w, k, n, 64U, 128U, false, true)) {
        throw std::invalid_argument(std::string(op) + ": TMA descriptor failed");
    }
    const unsigned int grid = compute_ws_grid(m, n);
    const auto sb = static_cast<std::size_t>(kWsFwdSmemBytes);
    if (pi8 != nullptr) {
        mxfp8_ffn_ws288_fwd_kernel<true><<<grid, 288U, sb, stream>>>(ta, tb, a);
    } else {
        mxfp8_ffn_ws288_fwd_kernel<false><<<grid, 288U, sb, stream>>>(ta, tb, a);
    }
}

void launch_mxfp8_ff2_dx_dgelu_bgrad_e5m2_sm120a(
    const std::uint8_t* dy,
    const float* sdy,
    const std::uint8_t* w,
    const float* sw,
    const std::int8_t* pi8,
    std::uint8_t* dz,
    float* db,
    const float* inv,
    std::uint32_t* am,
    int m,
    int k,
    int n,
    cudaStream_t stream
) {
    if (m <= 0) {
        return;
    }
    const char* op = "launch_mxfp8_ff2_dx_dgelu_bgrad_e5m2_sm120a";
    const WsFfnArgs a{sdy, sw, nullptr, dz, nullptr, db, inv, am, m, n, k};
    validate_ffn_launch(a, op);
    ensure_sm120a_ffn_attrs(stream);
    CUtensorMap ta{}, tb{}, tp{};
    if (!encode_tma_u8(ta, dy, k, m, 64U, 128U, false, true) ||
        !encode_tma_u8(tb, w, n, k, 128U, 64U, true, true) ||
        !encode_tma_u8(tp, pi8, n, m, 128U, 128U, true, false)) {
        throw std::invalid_argument(std::string(op) + ": TMA descriptor failed");
    }
    const unsigned int grid = compute_ws_grid(m, n);
    const auto sb = static_cast<std::size_t>(kWsDxSmemBytes);
    mxfp8_ffn_ws288_ff2_dx_kernel<<<grid, 288U, sb, stream>>>(ta, tb, tp, a);
}

}  // namespace hydra3::kernels
