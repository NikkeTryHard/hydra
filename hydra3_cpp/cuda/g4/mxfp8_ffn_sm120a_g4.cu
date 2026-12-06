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
#include "hydra3/kernels/g4/mxfp8_ffn_g4.cuh"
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
inline constexpr std::size_t kWsPreOff = static_cast<std::size_t>(kWsStages) * kWsTxBytesAB;
inline constexpr int kWsDxG4SmemBytes =
    static_cast<int>(kWsPreOff + static_cast<std::size_t>(kWsPreStages) * kWsStageBytesPre + 256U);

static_assert(kWsPreOff == 65536U);
static_assert(kWsDxG4SmemBytes == 98560);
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

// Register-only dGELU(x) using hardware MUFU tanh.approx + ex2.approx.
// Eliminates the 64 bank-conflicted s_lut LDS.32 lookups per tile epilogue.
__device__ __forceinline__ float fast_dgelu_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kInvSqrt2Pi = 0.3989422804014327f;
    constexpr float kNegHalfLog2E = -0.7213475204444817f;
    const float x2 = x * x;
    const float u = kSqrt2OverPi * x * fmaf(0.044715f, x2, 1.0f);
    float th = 0.0f, ex = 0.0f;
    asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(u));
    asm("ex2.approx.f32 %0, %1;\n" : "=f"(ex) : "f"(kNegHalfLog2E * x2));
    return fmaf(kInvSqrt2Pi * x, ex, 0.5f * (1.0f + th));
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
// register-only MUFU dGELU (no SMEM LUT), and red.global.v2.f32.add bgrad.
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
    if (warp == 0 && elect_one_ws()) {
        mbar_pairs_ws<kWsStages, true>(full0, empty0);
        mbar_pairs_ws<kWsPreStages, true>(pre_full0, pre_empty0);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("prefetch.tensormap [%0];\n" : : "l"(&tma_a) : "memory");
        asm volatile("prefetch.tensormap [%0];\n" : : "l"(&tma_b) : "memory");
        asm volatile("prefetch.tensormap [%0];\n" : : "l"(&tma_pre) : "memory");
    }
    __syncthreads();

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
    } else {
        const int warp_m = (warp >> 1) * 32, warp_n = (warp & 1) * 64;
        const int a_lr = lane & 15, a_lc = lane >> 4;
        const int b_lr = ((lane >> 4) << 3) + (lane & 7), b_lc = (lane >> 3) & 1;
        const int g_row = lane >> 2, q_id = lane & 3, g_col = q_id * 2;
        const int pre_ch = (warp_n >> 4) + q_id;
        const bool db_aligned8 = (p.dbias_f32 != nullptr) &&
            ((reinterpret_cast<std::uintptr_t>(p.dbias_f32) & 7U) == 0U);
        const float alpha = (*p.d_scale_dy) * (*p.d_scale_w);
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
            const std::uint8_t* cur_sPre =
                smem + kWsPreOff + static_cast<std::size_t>(ps_u) * kWsStageBytesPre;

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
                    const int sw_ch = pre_ch ^ (lr & 7);
                    const uint4 pre_v = *reinterpret_cast<const uint4*>(
                        cur_sPre + static_cast<std::size_t>(lr * kWsTileN + (sw_ch << 4))
                    );
                    std::uint16_t pre_p[8], fp8_p[8];
                    detail::unpack_64b_row_quad(pre_v, q_id, pre_p);
#pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const float x0 =
                            static_cast<float>(static_cast<std::int8_t>(pre_p[ni] & 0xFFU)) * 0.05f;
                        const float x1 =
                            static_cast<float>(static_cast<std::int8_t>(pre_p[ni] >> 8U)) * 0.05f;
                        const float g0 =
                            valid ? (acc[mi][ni][sub * 2 + 0] * alpha * fast_dgelu_f32(x0)) : 0.0f;
                        const float g1 =
                            valid ? (acc[mi][ni][sub * 2 + 1] * alpha * fast_dgelu_f32(x1)) : 0.0f;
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
        // Temporarily relax thread capture mode if first launch occurs inside a
        // captured CUDA Graph so the 98.5 KiB dynamic SMEM opt-in still lands.
        const bool capturing = detail::stream_is_capturing(stream);
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        const bool swapped =
            capturing && (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
        (void)cuInit(0U);
        detail::set_dyn_smem_and_carveout(
            reinterpret_cast<const void*>(mxfp8_ffn_ws288_ff2_dx_g4_kernel),
            kWsDxG4SmemBytes
        );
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
    const auto smem_b = static_cast<std::size_t>(kWsDxG4SmemBytes);
    mxfp8_ffn_ws288_ff2_dx_g4_kernel<<<grid, 288U, smem_b, stream>>>(ta, tb, tp, args);
}

}  // namespace hydra3::kernels
