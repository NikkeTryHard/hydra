#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

#include "detail/mxfp8_common.cuh"
#include "detail/pdl.cuh"
#include "hydra3/kernels/g4/mxfp8_gemm_g4.cuh"
#include "hydra3/kernels/mxfp8_ffn_sm120a.cuh"

namespace hydra3::kernels {

namespace {

constexpr int kGemmTileM = 128;
constexpr int kGemmTileN = 128;

struct Mxfp8GemmG4Args {
    const float* d_scale_a;
    const float* d_scale_b;
    const __nv_bfloat16* bias;
    void* out;
    const float* d_inv_scale_out;
    std::uint32_t* d_amax_out;
    int m;
    int n;
    int k;
};

#if HYDRA3_SM120A_MXFP8

__device__ __forceinline__ bool elect_one_gemm() {
    std::uint32_t pred = 0U;
    asm volatile("{ .reg .pred p_out; elect.sync _|p_out, 0xFFFFFFFF; selp.b32 %0, 1, 0, p_out; }\n"
                 : "=r"(pred));
    return pred != 0U;
}

__device__ __forceinline__ void mbar_expect_tx_gemm(std::uint32_t a, std::uint32_t b) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                 :
                 : "r"(a), "r"(b)
                 : "memory");
}

__device__ __forceinline__ void mbar_arrive_gemm(std::uint32_t a) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" : : "r"(a) : "memory");
}

__device__ __forceinline__ void mbar_wait_gemm(std::uint32_t a, std::uint32_t ph) {
    asm volatile(
        "{ .reg .pred p; WAIT_GEMM_G4_%=: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
        "p, [%0], %1; @!p bra WAIT_GEMM_G4_%=; }\n"
        :
        : "r"(a), "r"(ph)
        : "memory"
    );
}

__device__ __forceinline__ void tma_2d_gemm(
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
__device__ __forceinline__ void mbar_pairs_gemm(std::uint32_t f0, std::uint32_t e0) {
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

template <bool kAIsE5M2>
__device__ __forceinline__ void mma_fp8_pair(
    float (&acc)[2][8][4],
    int pair,
    const std::uint32_t (&a_reg)[2][4],
    uint4 b
) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        auto& c0 = acc[mi][pair * 2 + 0];
        auto& c1 = acc[mi][pair * 2 + 1];
        const auto& ar = a_reg[mi];
        if constexpr (kAIsE5M2) {
            detail::mma_mxfp8_e5m2_e4m3(
                c0[0],
                c0[1],
                c0[2],
                c0[3],
                ar[0],
                ar[1],
                ar[2],
                ar[3],
                b.x,
                b.y
            );
            detail::mma_mxfp8_e5m2_e4m3(
                c1[0],
                c1[1],
                c1[2],
                c1[3],
                ar[0],
                ar[1],
                ar[2],
                ar[3],
                b.z,
                b.w
            );
        } else {
            detail::mma_mxfp8_e4m3_e4m3(
                c0[0],
                c0[1],
                c0[2],
                c0[3],
                ar[0],
                ar[1],
                ar[2],
                ar[3],
                b.x,
                b.y
            );
            detail::mma_mxfp8_e4m3_e4m3(
                c1[0],
                c1[1],
                c1[2],
                c1[3],
                ar[0],
                ar[1],
                ar[2],
                ar[3],
                b.z,
                b.w
            );
        }
    }
}

__device__ __forceinline__ void st_global_cg_u4(void* dst, uint4 v) {
    asm volatile("st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void reduce_amax_gemm_warps8(
    float local_max,
    float* s_am,
    int warp,
    int lane,
    int tid,
    std::uint32_t* d_am
) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(detail::kFullMask, local_max, off));
    }
    asm volatile("bar.sync 2, 256;\n" ::: "memory");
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

// G4-tuned sm_120a native unit-scale MXFP8 TMA GEMM (288T: 1 TMA warp + 8 MMA warps,
// 1 CTA/SM): column-major N-tile persistence for B L2 pinning, exact-zero FMA parity with
// fast_accum=0, WB uint4 BF16 stores (L2-hot) and CG uint4 E4M3 stores + optional amax.
template <int kTileK, int kStages, bool kAIsE5M2, bool kFp8Out, bool kHasBias, bool kFullM>
__global__ __launch_bounds__(288, 1) void mxfp8_gemm_tma_g4_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    Mxfp8GemmG4Args p
) {
#if HYDRA3_SM120A_MXFP8
    constexpr int kKsIters = kTileK / 32;
    constexpr std::uint32_t kStageBytesA = static_cast<std::uint32_t>(kGemmTileM * kTileK);
    constexpr std::uint32_t kStageBytesB = static_cast<std::uint32_t>(kGemmTileN * kTileK);
    constexpr std::uint32_t kTxBytesAB = kStageBytesA + kStageBytesB;
    constexpr std::uint32_t kSmemRingBytes = static_cast<std::uint32_t>(kStages) * kTxBytesAB;

    extern __shared__ __align__(1024) std::uint8_t smem[];
    const auto sA0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));
    const std::uint32_t sB0 = sA0 + static_cast<std::uint32_t>(kStages) * kStageBytesA;
    const std::uint32_t full0 = sA0 + kSmemRingBytes;
    const std::uint32_t empty0 = full0 + static_cast<std::uint32_t>(kStages) * 8U;

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    if (warp == 0 && elect_one_gemm()) {
        mbar_pairs_gemm<kStages, true>(full0, empty0);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("prefetch.tensormap [%0];\n" : : "l"(&tma_a) : "memory");
        asm volatile("prefetch.tensormap [%0];\n" : : "l"(&tma_b) : "memory");
    }
    __syncthreads();
    detail::pdl_wait();

    const int k_tiles = p.k / kTileK;
    const int m_tiles = (p.m + kGemmTileM - 1) / kGemmTileM;
    const int total_tiles = m_tiles * (p.n / kGemmTileN);
    const int bid = static_cast<int>(blockIdx.x), gdim = static_cast<int>(gridDim.x);
    const int t0 = (bid * total_tiles) / gdim;
    const int t1 = ((bid + 1) * total_tiles) / gdim;

    if (warp == 8) {
        if (elect_one_gemm()) {
            int pslot = 0;
            for (int t = t0; t < t1; ++t) {
                const int nt = t / m_tiles, mt = t - nt * m_tiles;
                const auto m_row = static_cast<std::int32_t>(mt * kGemmTileM);
                const auto n_col = static_cast<std::int32_t>(nt * kGemmTileN);
                for (int kt = 0; kt < k_tiles; ++kt) {
                    const auto su = static_cast<std::uint32_t>(pslot % kStages);
                    const auto e_ph = static_cast<std::uint32_t>(((pslot / kStages) & 1) ^ 1);
                    if (pslot >= kStages) {
                        mbar_wait_gemm(empty0 + su * 8U, e_ph);
                    }
                    const std::uint32_t fm = full0 + su * 8U;
                    const auto kc = static_cast<std::int32_t>(kt * kTileK);
                    mbar_expect_tx_gemm(fm, kTxBytesAB);
                    tma_2d_gemm(sA0 + su * kStageBytesA, &tma_a, kc, m_row, fm);
                    tma_2d_gemm(sB0 + su * kStageBytesB, &tma_b, kc, n_col, fm);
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
        const float alpha = (*p.d_scale_a) * (*p.d_scale_b);
        [[maybe_unused]] const float inv_s = kFp8Out ? *p.d_inv_scale_out : 0.0f;
        [[maybe_unused]] float local_max = 0.0f;
        [[maybe_unused]] float b_lo[8]{}, b_hi[8]{};
        [[maybe_unused]] int cur_nt = -1;
        int cslot = 0;

        for (int t = t0; t < t1; ++t) {
            const int nt = t / m_tiles, mt = t - nt * m_tiles;
            const int m_row = mt * kGemmTileM, n_col = nt * kGemmTileN;
            if constexpr (kHasBias) {
                if (nt != cur_nt) {
#pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const int nc = n_col + warp_n + ni * 8 + g_col;
                        const float2 bf = __bfloat1622float2(
                            __ldg(reinterpret_cast<const __nv_bfloat162*>(p.bias + nc))
                        );
                        b_lo[ni] = bf.x;
                        b_hi[ni] = bf.y;
                    }
                    cur_nt = nt;
                }
            }

            float acc[2][8][4]{};
            for (int kt = 0; kt < k_tiles; ++kt) {
                const auto su = static_cast<std::uint32_t>(cslot % kStages);
                const auto f_ph = static_cast<std::uint32_t>((cslot / kStages) & 1);
                ++cslot;
                mbar_wait_gemm(full0 + su * 8U, f_ph);
                const std::uint32_t cur_sA = sA0 + su * kStageBytesA;
                const std::uint32_t cur_sB = sB0 + su * kStageBytesB;
#pragma unroll
                for (int ks = 0; ks < kKsIters; ++ks) {
                    const int kc = ks * 2;
                    std::uint32_t a_reg[2][4];
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int r = warp_m + mi * 16 + a_lr;
                        const int c_sw = (kTileK == 128) ? ((kc + a_lc) ^ (r & 7))
                                                         : ((kc + a_lc) ^ ((r >> 1) & 3));
                        const auto a_off = static_cast<std::uint32_t>(r * kTileK + (c_sw << 4));
                        detail::ldmatrix_x4(
                            a_reg[mi][0],
                            a_reg[mi][1],
                            a_reg[mi][2],
                            a_reg[mi][3],
                            cur_sA + a_off
                        );
                    }
#pragma unroll
                    for (int pair = 0; pair < 4; ++pair) {
                        const int nr = warp_n + pair * 16 + b_lr;
                        const int c_sw = (kTileK == 128) ? ((kc + b_lc) ^ (nr & 7))
                                                         : ((kc + b_lc) ^ ((nr >> 1) & 3));
                        std::uint32_t b00 = 0U, b01 = 0U, b10 = 0U, b11 = 0U;
                        const auto b_off = static_cast<std::uint32_t>(nr * kTileK + (c_sw << 4));
                        detail::ldmatrix_x4(b00, b01, b10, b11, cur_sB + b_off);
                        mma_fp8_pair<kAIsE5M2>(acc, pair, a_reg, make_uint4(b00, b01, b10, b11));
                    }
                }
                if (elect_one_gemm()) {
                    mbar_arrive_gemm(empty0 + su * 8U);
                }
            }
            if (t + 1 == t1) {
                detail::pdl_trigger();
            }

#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int gr = m_row + warp_m + mi * 16 + g_row + sub * 8;
                    const bool valid = kFullM || (gr < p.m);
                    const std::size_t row_col =
                        static_cast<std::size_t>(gr) * static_cast<std::size_t>(p.n) +
                        static_cast<std::size_t>(n_col + warp_n);
                    float v0[8], v1[8];
#pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        v0[ni] = acc[mi][ni][sub * 2 + 0] * alpha;
                        v1[ni] = acc[mi][ni][sub * 2 + 1] * alpha;
                        if constexpr (kHasBias) {
                            v0[ni] += b_lo[ni];
                            v1[ni] += b_hi[ni];
                        }
                    }
                    if constexpr (kFp8Out) {
                        std::uint16_t fp8_p[8];
#pragma unroll
                        for (int ni = 0; ni < 8; ++ni) {
                            if (valid) {
                                local_max = fmaxf(local_max, fmaxf(fabsf(v0[ni]), fabsf(v1[ni])));
                            }
                            fp8_p[ni] = detail::f32x2_to_e4m3x2(v0[ni] * inv_s, v1[ni] * inv_s);
                        }
                        const uint4 out_v = detail::pack_64b_row_quad(fp8_p, q_id);
                        if (valid) {
                            st_global_cg_u4(
                                static_cast<std::uint8_t*>(p.out) + row_col + q_id * 16,
                                out_v
                            );
                        }
                    } else {
                        std::uint32_t bf_w[8];
#pragma unroll
                        for (int ni = 0; ni < 8; ++ni) {
                            const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0[ni], v1[ni]);
                            std::memcpy(&bf_w[ni], &b2, sizeof(bf_w[ni]));
                        }
                        const uint4 q0 = make_uint4(bf_w[0], bf_w[1], bf_w[2], bf_w[3]);
                        const uint4 q1 = make_uint4(bf_w[4], bf_w[5], bf_w[6], bf_w[7]);
                        const uint4 st0 = detail::transpose_4x4_u32(q0, q_id);
                        const uint4 st1 = detail::transpose_4x4_u32(q1, q_id);
                        if (valid) {
                            auto* dst = static_cast<__nv_bfloat16*>(p.out) + row_col;
                            *reinterpret_cast<uint4*>(dst + q_id * 8) = st0;
                            *reinterpret_cast<uint4*>(dst + 32 + q_id * 8) = st1;
                        }
                    }
                }
            }
        }

        if constexpr (kFp8Out) {
            if (p.d_amax_out != nullptr) {
                auto* s_am = reinterpret_cast<float*>(
                    smem + kSmemRingBytes + static_cast<std::size_t>(kStages) * 16U
                );
                reduce_amax_gemm_warps8(local_max, s_am, warp, lane, tid, p.d_amax_out);
            }
        }
    }

    __syncthreads();
    if (warp == 0 && elect_one_gemm()) {
        mbar_pairs_gemm<kStages, false>(full0, empty0);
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

template <int kTileK>
bool encode_tma_gemm_u8(CUtensorMap& map, const void* ptr, int outer, int inner) noexcept {
    if (ptr == nullptr || (reinterpret_cast<std::uintptr_t>(ptr) & 15U) != 0U || inner <= 0 ||
        outer <= 0 || (inner % kTileK) != 0) {
        return false;
    }
    const cuuint64_t gd[2] = {static_cast<std::uint64_t>(inner), static_cast<std::uint64_t>(outer)};
    const cuuint64_t gs[1] = {static_cast<std::uint64_t>(inner)};
    const cuuint32_t bd[2] = {static_cast<std::uint32_t>(kTileK), 128U};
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
               (kTileK == 128) ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B,
               CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
           ) == CUDA_SUCCESS;
}

template <
    int kTileK,
    int kStages,
    bool kAIsE5M2,
    bool kFp8Out,
    bool kHasBias,
    bool kFullM,
    int kSmemBytes>
void ensure_sm120a_gemm_g4_attrs(cudaStream_t stream) noexcept {
    static std::once_flag once;
    std::call_once(once, [stream]() {
        const bool capturing = detail::stream_is_capturing(stream);
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        const bool swapped =
            capturing && (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
        (void)cuInit(0U);
        auto* fn = mxfp8_gemm_tma_g4_kernel<kTileK, kStages, kAIsE5M2, kFp8Out, kHasBias, kFullM>;
        detail::set_dyn_smem_and_carveout(reinterpret_cast<const void*>(fn), kSmemBytes);
        if (swapped) {
            (void)cudaThreadExchangeStreamCaptureMode(&mode);
        }
    });
}

template <int kTileK, int kStages, bool kAIsE5M2, bool kFp8Out, bool kHasBias, bool kFullM>
void launch_variant(const Mxfp8GemmG4Params& p, cudaStream_t stream) {
    constexpr int kSmemBytes = kStages * (256 * kTileK) + kStages * 16 + 32;
    static_assert(kSmemBytes <= 101376);
    ensure_sm120a_gemm_g4_attrs<kTileK, kStages, kAIsE5M2, kFp8Out, kHasBias, kFullM, kSmemBytes>(
        stream
    );
    auto* fn = mxfp8_gemm_tma_g4_kernel<kTileK, kStages, kAIsE5M2, kFp8Out, kHasBias, kFullM>;

    CUtensorMap ta{}, tb{};
    if (!encode_tma_gemm_u8<kTileK>(ta, p.a, p.m, p.k) ||
        !encode_tma_gemm_u8<kTileK>(tb, p.b, p.n, p.k)) {
        throw std::invalid_argument("launch_mxfp8_gemm_g4: TMA descriptor failed");
    }
    const int total_tiles = ((p.m + kGemmTileM - 1) / kGemmTileM) * (p.n / kGemmTileN);
    const unsigned int grid =
        static_cast<unsigned int>(std::min(detail::query_sm_count(), total_tiles));
    const Mxfp8GemmG4Args args{
        p.d_scale_a,
        p.d_scale_b,
        p.bias,
        p.out,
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
        static_cast<std::size_t>(kSmemBytes),
        stream,
        attr,
        true
    );
    (void)cudaLaunchKernelEx(&cfg, fn, ta, tb, args);
}

template <int kTileK, int kStages, bool kAIsE5M2, bool kFp8Out>
void dispatch_bias_full(const Mxfp8GemmG4Params& p, cudaStream_t stream) {
    const bool has_bias = (p.bias != nullptr);
    const bool full_m = (kTileK == 128) && ((p.m % kGemmTileM) == 0);
    if constexpr (kAIsE5M2) {
        if (!has_bias) {
            if (full_m) {
                launch_variant<kTileK, kStages, true, false, false, true>(p, stream);
            } else {
                launch_variant<kTileK, kStages, true, false, false, false>(p, stream);
            }
        } else {
            launch_variant<kTileK, kStages, true, false, true, false>(p, stream);
        }
        return;
    }
    if (!has_bias && full_m) {
        launch_variant<kTileK, kStages, false, kFp8Out, false, true>(p, stream);
    } else if (!has_bias) {
        launch_variant<kTileK, kStages, false, kFp8Out, false, false>(p, stream);
    } else if (full_m) {
        launch_variant<kTileK, kStages, false, kFp8Out, true, true>(p, stream);
    } else {
        launch_variant<kTileK, kStages, false, kFp8Out, true, false>(p, stream);
    }
}

template <int kTileK, int kStages>
void dispatch_dtype(const Mxfp8GemmG4Params& p, cudaStream_t stream) {
    if (p.a_is_e5m2) {
        dispatch_bias_full<kTileK, kStages, true, false>(p, stream);
    } else if (p.fp8_out) {
        dispatch_bias_full<kTileK, kStages, false, true>(p, stream);
    } else {
        dispatch_bias_full<kTileK, kStages, false, false>(p, stream);
    }
}

bool ptr_aligned16(const void* ptr) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) & 15U) == 0U;
}

}  // namespace

bool mxfp8_gemm_g4_supported(const Mxfp8GemmG4Params& p) noexcept {
    return sm120a_ffn_fused_available() && p.m > 0 && p.n >= 128 && (p.n % 128) == 0 && p.k >= 64 &&
        (p.k % 64) == 0 && p.a != nullptr && p.b != nullptr && p.out != nullptr &&
        p.d_scale_a != nullptr && p.d_scale_b != nullptr &&
        (!p.fp8_out || p.d_inv_scale_out != nullptr) && !(p.a_is_e5m2 && p.fp8_out) &&
        ptr_aligned16(p.a) && ptr_aligned16(p.b) && ptr_aligned16(p.out) &&
        (p.bias == nullptr || ptr_aligned16(p.bias));
}

void launch_mxfp8_gemm_g4(const Mxfp8GemmG4Params& p, cudaStream_t stream) {
    if (p.m <= 0) {
        return;
    }
    if (!mxfp8_gemm_g4_supported(p)) {
        throw std::invalid_argument("launch_mxfp8_gemm_g4: unsupported shape or alignment");
    }
    if ((p.k % 128) == 0 && !(p.fp8_out && p.m <= 12288)) {
        dispatch_dtype<128, 3>(p, stream);
    } else {
        dispatch_dtype<64, 4>(p, stream);
    }
}

}  // namespace hydra3::kernels
