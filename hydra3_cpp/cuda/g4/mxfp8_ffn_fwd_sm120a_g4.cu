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
#include "detail/pdl.cuh"
#include "hydra3/kernels/g4/mxfp8_ffn_g4.cuh"
#include "hydra3/kernels/mxfp8_ffn_sm120a.cuh"

namespace hydra3::kernels {

namespace {

constexpr int kFfnFwdTileN = 128;
constexpr int kFfnFwdTileK = 128;

struct WsFwdG4Args {
    const float* d_scale_a;
    const float* d_scale_b;
    const __nv_bfloat16* bias;
    std::uint8_t* out_fp8;
    std::int8_t* pre_i8_out;
    const float* d_inv_scale_out;
    std::uint32_t* d_amax_out;
    int m;
    int n;
    int k;
};

#if HYDRA3_SM120A_MXFP8

__device__ __forceinline__ bool elect_one_ffn() {
    std::uint32_t pred = 0U;
    asm volatile("{ .reg .pred p_out; elect.sync _|p_out, 0xFFFFFFFF; selp.b32 %0, 1, 0, p_out; }\n"
                 : "=r"(pred));
    return pred != 0U;
}

__device__ __forceinline__ void mbar_expect_tx_ffn(std::uint32_t a, std::uint32_t b) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                 :
                 : "r"(a), "r"(b)
                 : "memory");
}

__device__ __forceinline__ void mbar_arrive_ffn(std::uint32_t a) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" : : "r"(a) : "memory");
}

__device__ __forceinline__ void mbar_wait_ffn(std::uint32_t a, std::uint32_t ph) {
    asm volatile(
        "{ .reg .pred p; WAIT_FFN_G4_%=: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
        "p, [%0], %1; @!p bra WAIT_FFN_G4_%=; }\n"
        :
        : "r"(a), "r"(ph)
        : "memory"
    );
}

__device__ __forceinline__ void tma_2d_ffn(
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

template <int kStages, std::uint32_t kMmaWarps, bool kInit>
__device__ __forceinline__ void mbar_pairs_ffn(std::uint32_t f0, std::uint32_t e0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
        const auto off = static_cast<std::uint32_t>(s) * 8U;
        if constexpr (kInit) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" : : "r"(f0 + off) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                         :
                         : "r"(e0 + off), "r"(kMmaWarps)
                         : "memory");
        } else {
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" : : "r"(f0 + off) : "memory");
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" : : "r"(e0 + off) : "memory");
        }
    }
}

__device__ __forceinline__ void st_global_cg_u4(void* dst, uint4 v) {
    asm volatile("st.global.cg.v4.b32 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

template <int kMmaWarps>
__device__ __forceinline__ void reduce_amax_ffn_warps(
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
    if constexpr (kMmaWarps == 8) {
        asm volatile("bar.sync 2, 256;\n" ::: "memory");
    } else {
        asm volatile("bar.sync 2, 128;\n" ::: "memory");
    }
    if (lane == 0) {
        s_am[warp] = local_max;
    }
    if constexpr (kMmaWarps == 8) {
        asm volatile("bar.sync 2, 256;\n" ::: "memory");
    } else {
        asm volatile("bar.sync 2, 128;\n" ::: "memory");
    }
    if (tid == 0) {
        float cm = s_am[0];
#pragma unroll
        for (int w = 1; w < kMmaWarps; ++w) {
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

template <int kTileM, int kMmaWarps, int kStages, bool kSavePreI8, bool kFullM>
__device__ __forceinline__ void mxfp8_ffn_fwd_g4_body(
    const CUtensorMap& tma_a,
    const CUtensorMap& tma_b,
    const WsFwdG4Args& p
) {
    constexpr int kKsIters = kFfnFwdTileK / 32;
    constexpr std::uint32_t kStageBytesA = static_cast<std::uint32_t>(kTileM * kFfnFwdTileK);
    constexpr std::uint32_t kStageBytesB = static_cast<std::uint32_t>(kFfnFwdTileN * kFfnFwdTileK);
    constexpr std::uint32_t kTxBytesAB = kStageBytesA + kStageBytesB;
    constexpr std::uint32_t kSmemRingBytes = static_cast<std::uint32_t>(kStages) * kTxBytesAB;

    extern __shared__ __align__(1024) std::uint8_t smem[];
    const auto sA0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));
    const std::uint32_t sB0 = sA0 + static_cast<std::uint32_t>(kStages) * kStageBytesA;
    const std::uint32_t full0 = sA0 + kSmemRingBytes;
    const std::uint32_t empty0 = full0 + static_cast<std::uint32_t>(kStages) * 8U;

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    if (warp == 0 && elect_one_ffn()) {
        mbar_pairs_ffn<kStages, static_cast<std::uint32_t>(kMmaWarps), true>(full0, empty0);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("prefetch.tensormap [%0];\n" : : "l"(&tma_a) : "memory");
        asm volatile("prefetch.tensormap [%0];\n" : : "l"(&tma_b) : "memory");
    }
    __syncthreads();
    detail::pdl_wait();

    const int k_tiles = p.k / kFfnFwdTileK;
    const int m_tiles = (p.m + kTileM - 1) / kTileM;
    const int total_tiles = m_tiles * (p.n / kFfnFwdTileN);
    const int bid = static_cast<int>(blockIdx.x), gdim = static_cast<int>(gridDim.x);
    const int t0 = (bid * total_tiles) / gdim;
    const int t1 = ((bid + 1) * total_tiles) / gdim;

    if (warp == kMmaWarps) {
        if (elect_one_ffn()) {
            std::uint32_t su = 0U, e_ph = 1U;
            int produced = 0;
            for (int t = t0; t < t1; ++t) {
                const int nt = t / m_tiles, mt = t - nt * m_tiles;
                const auto m_row = static_cast<std::int32_t>(mt * kTileM);
                const auto n_col = static_cast<std::int32_t>(nt * kFfnFwdTileN);
                for (int kt = 0; kt < k_tiles; ++kt) {
                    if (produced >= kStages) {
                        mbar_wait_ffn(empty0 + su * 8U, e_ph);
                    }
                    const std::uint32_t fm = full0 + su * 8U;
                    const auto kc = static_cast<std::int32_t>(kt * kFfnFwdTileK);
                    mbar_expect_tx_ffn(fm, kTxBytesAB);
                    tma_2d_ffn(sA0 + su * kStageBytesA, &tma_a, kc, m_row, fm);
                    tma_2d_ffn(sB0 + su * kStageBytesB, &tma_b, kc, n_col, fm);
                    ++produced;
                    if (++su == static_cast<std::uint32_t>(kStages)) {
                        su = 0U;
                        e_ph ^= 1U;
                    }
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
        const float inv_s = *p.d_inv_scale_out;
        float local_max = 0.0f;
        float b_lo[8]{}, b_hi[8]{};
        int cur_nt = -1;
        std::uint32_t su = 0U, f_ph = 0U;

        for (int t = t0; t < t1; ++t) {
            const int nt = t / m_tiles, mt = t - nt * m_tiles;
            const int m_row = mt * kTileM, n_col = nt * kFfnFwdTileN;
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

            float acc[2][8][4]{};
            for (int kt = 0; kt < k_tiles; ++kt) {
                mbar_wait_ffn(full0 + su * 8U, f_ph);
                const std::uint32_t cur_sA = sA0 + su * kStageBytesA;
                const std::uint32_t cur_sB = sB0 + su * kStageBytesB;
#pragma unroll
                for (int ks = 0; ks < kKsIters; ++ks) {
                    const int kc = ks * 2;
                    std::uint32_t a_reg[2][4];
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int r = warp_m + mi * 16 + a_lr;
                        const int c_sw = (kc + a_lc) ^ (r & 7);
                        const auto a_off =
                            static_cast<std::uint32_t>(r * kFfnFwdTileK + (c_sw << 4));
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
                        const int c_sw = (kc + b_lc) ^ (nr & 7);
                        std::uint32_t b00 = 0U, b01 = 0U, b10 = 0U, b11 = 0U;
                        const auto b_off =
                            static_cast<std::uint32_t>(nr * kFfnFwdTileK + (c_sw << 4));
                        detail::ldmatrix_x4(b00, b01, b10, b11, cur_sB + b_off);
#pragma unroll
                        for (int mi = 0; mi < 2; ++mi) {
                            auto& c0 = acc[mi][pair * 2 + 0];
                            auto& c1 = acc[mi][pair * 2 + 1];
                            const auto& ar = a_reg[mi];
                            detail::mma_mxfp8_e4m3_e4m3(
                                c0[0],
                                c0[1],
                                c0[2],
                                c0[3],
                                ar[0],
                                ar[1],
                                ar[2],
                                ar[3],
                                b00,
                                b01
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
                                b10,
                                b11
                            );
                        }
                    }
                }
                if (elect_one_ffn()) {
                    mbar_arrive_ffn(empty0 + su * 8U);
                }
                if (++su == static_cast<std::uint32_t>(kStages)) {
                    su = 0U;
                    f_ph ^= 1U;
                }
            }
            if (t + 1 == t1) {
                detail::pdl_trigger();
            }
            if constexpr (kSavePreI8) {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int gr = m_row + warp_m + mi * 16 + g_row + sub * 8;
                        const bool valid = kFullM || (gr < p.m);
                        const std::size_t off =
                            static_cast<std::size_t>(gr) * static_cast<std::size_t>(p.n) +
                            static_cast<std::size_t>(n_col + warp_n + q_id * 16);
                        float p0[8], p1[8];
                        std::uint32_t th_u[8];
                        std::uint16_t i8_p[8];
#pragma unroll
                        for (int ni = 0; ni < 8; ++ni) {
                            p0[ni] = acc[mi][ni][sub * 2 + 0] * alpha + b_lo[ni];
                            p1[ni] = acc[mi][ni][sub * 2 + 1] * alpha + b_hi[ni];
                            i8_p[ni] = detail::quant_pre_gelu_i8x2(p0[ni], p1[ni]);
                            th_u[ni] = detail::fast_gelu_tanh_bf16x2(p0[ni], p1[ni]);
                        }
                        const uint4 i8_v = detail::pack_64b_row_quad(i8_p, q_id);
                        if (valid) {
                            __stcs(reinterpret_cast<uint4*>(p.pre_i8_out + off), i8_v);
                        }
                        std::uint16_t fp8_p[8];
#pragma unroll
                        for (int ni = 0; ni < 8; ++ni) {
                            const float2 y =
                                detail::fast_gelu_finish_bf16x2(p0[ni], p1[ni], th_u[ni]);
                            if (valid) {
                                local_max = fmaxf(local_max, fmaxf(fabsf(y.x), fabsf(y.y)));
                            }
                            fp8_p[ni] = detail::f32x2_to_e4m3x2(y.x * inv_s, y.y * inv_s);
                        }
                        const uint4 out_v = detail::pack_64b_row_quad(fp8_p, q_id);
                        if (valid) {
                            st_global_cg_u4(p.out_fp8 + off, out_v);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int gr = m_row + warp_m + mi * 16 + g_row + sub * 8;
                        const bool valid = kFullM || (gr < p.m);
                        const std::size_t off =
                            static_cast<std::size_t>(gr) * static_cast<std::size_t>(p.n) +
                            static_cast<std::size_t>(n_col + warp_n + q_id * 16);
                        std::uint16_t fp8_p[8];
#pragma unroll
                        for (int ni = 0; ni < 8; ++ni) {
                            const float p0 = acc[mi][ni][sub * 2 + 0] * alpha + b_lo[ni];
                            const float p1 = acc[mi][ni][sub * 2 + 1] * alpha + b_hi[ni];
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
                    }
                }
            }
        }
        if (p.d_amax_out != nullptr) {
            auto* s_am = reinterpret_cast<float*>(
                smem + kSmemRingBytes + static_cast<std::size_t>(kStages) * 16U
            );
            reduce_amax_ffn_warps<kMmaWarps>(local_max, s_am, warp, lane, tid, p.d_amax_out);
        }
    }
    __syncthreads();
    if (warp == 0 && elect_one_ffn()) {
        mbar_pairs_ffn<kStages, static_cast<std::uint32_t>(kMmaWarps), false>(full0, empty0);
    }
}

#endif  // HYDRA3_SM120A_MXFP8

template <bool kSavePreI8, bool kFullM>
__global__ __launch_bounds__(288, 1) void mxfp8_ffn_ws288_fwd_g4_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    WsFwdG4Args p
) {
#if HYDRA3_SM120A_MXFP8
    mxfp8_ffn_fwd_g4_body<128, 8, 3, kSavePreI8, kFullM>(tma_a, tma_b, p);
#else
    (void)tma_a;
    (void)tma_b;
    (void)p;
#ifdef __CUDA_ARCH__
    __trap();
#endif
#endif
}

constexpr int kWs288FwdG4SmemBytes = 3 * ((128 + 128) * 128) + 3 * 16 + 32;
static_assert(kWs288FwdG4SmemBytes == 98384);
static_assert(kWs288FwdG4SmemBytes <= 101376);

bool encode_tma_ffn_fwd_g4(
    CUtensorMap& map,
    const void* ptr,
    int outer,
    int inner,
    int box_m
) noexcept {
    if (ptr == nullptr || (reinterpret_cast<std::uintptr_t>(ptr) & 15U) != 0U || inner <= 0 ||
        outer <= 0 || (inner % kFfnFwdTileK) != 0) {
        return false;
    }
    const cuuint64_t gd[2] = {static_cast<std::uint64_t>(inner), static_cast<std::uint64_t>(outer)};
    const cuuint64_t gs[1] = {static_cast<std::uint64_t>(inner)};
    const cuuint32_t bd[2] = {
        static_cast<std::uint32_t>(kFfnFwdTileK),
        static_cast<std::uint32_t>(box_m)
    };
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
               CU_TENSOR_MAP_SWIZZLE_128B,
               CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
           ) == CUDA_SUCCESS;
}

void ensure_sm120a_ffn_fwd_g4_attrs(cudaStream_t stream) noexcept {
    static std::once_flag once;
    std::call_once(once, [stream]() {
        const bool capturing = detail::stream_is_capturing(stream);
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        const bool swapped =
            capturing && (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
        (void)cuInit(0U);
        for (const void* fn : {
                 reinterpret_cast<const void*>(mxfp8_ffn_ws288_fwd_g4_kernel<true, true>),
                 reinterpret_cast<const void*>(mxfp8_ffn_ws288_fwd_g4_kernel<true, false>),
                 reinterpret_cast<const void*>(mxfp8_ffn_ws288_fwd_g4_kernel<false, true>),
                 reinterpret_cast<const void*>(mxfp8_ffn_ws288_fwd_g4_kernel<false, false>),
             }) {
            detail::set_dyn_smem_and_carveout(fn, kWs288FwdG4SmemBytes);
        }
        if (swapped) {
            (void)cudaThreadExchangeStreamCaptureMode(&mode);
        }
    });
}

template <bool kSavePreI8, bool kFullM>
void launch_ffn_fwd_variant(const Mxfp8FfnFwdG4Params& p, cudaStream_t stream) {
    constexpr int kTileM = 128;
    ensure_sm120a_ffn_fwd_g4_attrs(stream);
    CUtensorMap ta{}, tb{};
    if (!encode_tma_ffn_fwd_g4(ta, p.x_fp8, p.m, p.k, kTileM) ||
        !encode_tma_ffn_fwd_g4(tb, p.w_fp8, p.n, p.k, kFfnFwdTileN)) {
        throw std::invalid_argument(
            "launch_mxfp8_ff0_fwd_gelu_fp8_sm120a_g4: TMA descriptor failed"
        );
    }
    const int total_tiles = ((p.m + kTileM - 1) / kTileM) * (p.n / kFfnFwdTileN);
    const unsigned int grid =
        static_cast<unsigned int>(std::min(detail::query_sm_count(), total_tiles));
    const WsFwdG4Args args{
        p.d_scale_x,
        p.d_scale_w,
        p.bias,
        p.out_fp8,
        p.pre_i8_out,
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
        static_cast<std::size_t>(kWs288FwdG4SmemBytes),
        stream,
        attr,
        true
    );
    (void)cudaLaunchKernelEx(&cfg, mxfp8_ffn_ws288_fwd_g4_kernel<kSavePreI8, kFullM>, ta, tb, args);
}

void dispatch_ffn_fwd_g4(const Mxfp8FfnFwdG4Params& p, cudaStream_t stream) {
    const bool save_i8 = (p.pre_i8_out != nullptr);
    const bool full_m = ((p.m % 128) == 0);
    if (save_i8 && full_m) {
        launch_ffn_fwd_variant<true, true>(p, stream);
    } else if (save_i8) {
        launch_ffn_fwd_variant<true, false>(p, stream);
    } else if (full_m) {
        launch_ffn_fwd_variant<false, true>(p, stream);
    } else {
        launch_ffn_fwd_variant<false, false>(p, stream);
    }
}

}  // namespace

void launch_mxfp8_ff0_fwd_gelu_fp8_sm120a_g4(const Mxfp8FfnFwdG4Params& p, cudaStream_t stream) {
    if (p.m <= 0) {
        return;
    }
    const char* const op = "launch_mxfp8_ff0_fwd_gelu_fp8_sm120a_g4";
    if (!sm120a_ffn_fused_available()) {
        throw std::runtime_error(std::string(op) + " requires compute capability 12.0");
    }
    if (p.k < kFfnFwdTileK || (p.k % kFfnFwdTileK) != 0 || p.n < kFfnFwdTileN ||
        (p.n % kFfnFwdTileN) != 0) {
        throw std::invalid_argument(std::string(op) + ": width%128!=0 or ff%128!=0");
    }
    if (p.x_fp8 == nullptr || p.w_fp8 == nullptr || p.d_scale_x == nullptr ||
        p.d_scale_w == nullptr || p.d_inv_scale_out == nullptr || p.out_fp8 == nullptr ||
        (reinterpret_cast<std::uintptr_t>(p.x_fp8) & 15U) != 0U ||
        (reinterpret_cast<std::uintptr_t>(p.w_fp8) & 15U) != 0U ||
        (reinterpret_cast<std::uintptr_t>(p.out_fp8) & 15U) != 0U ||
        (p.pre_i8_out != nullptr && (reinterpret_cast<std::uintptr_t>(p.pre_i8_out) & 15U) != 0U) ||
        (p.bias != nullptr && (reinterpret_cast<std::uintptr_t>(p.bias) & 3U) != 0U)) {
        throw std::invalid_argument(std::string(op) + ": bad pointer/alignment");
    }
    dispatch_ffn_fwd_g4(p, stream);
}

}  // namespace hydra3::kernels
