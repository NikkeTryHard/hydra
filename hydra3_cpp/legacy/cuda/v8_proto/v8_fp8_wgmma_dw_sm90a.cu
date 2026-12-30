#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>

#include "detail/v8_wgmma_sm90a_common.cuh"
#include "hydra3/kernels/v8_ffn_moe.cuh"

namespace hydra3::kernels::v8::detail {

namespace {

inline constexpr int kDwStoreOverwrite = 0;
inline constexpr int kDwStoreAccum = 1;
inline constexpr int kDwStoreAtomicAdd = 2;

#if HYDRA3_V8_SM90A

template <int kBN>
__device__ __forceinline__ void epilogue_dw_f32_sm90a(
    const float (&final_acc)[kBN / 2],
    float* dst_f32,
    int m_base,
    int n_base,
    int m_dim,
    int n_dim,
    int math_wg,
    int wg_warp,
    int lane,
    int store_mode
) {
    constexpr int kColBlocks = kBN / 8;
    const int g_r0 = m_base + math_wg * 64 + wg_warp * 16 + (lane >> 2);
    const int g_r1 = g_r0 + 8;
    const int local_c_base = (lane & 3) * 2;

#pragma unroll
    for (int i = 0; i < kColBlocks; ++i) {
        const int g_c = n_base + i * 8 + local_c_base;
        if (g_c >= n_dim) {
            continue;
        }
        const float v00 = final_acc[i * 4 + 0];
        const float v01 = final_acc[i * 4 + 1];
        const float v10 = final_acc[i * 4 + 2];
        const float v11 = final_acc[i * 4 + 3];

        if (g_r0 < m_dim) {
            float* ptr0 = dst_f32 +
                static_cast<std::size_t>(g_r0) * static_cast<std::size_t>(n_dim) +
                static_cast<std::size_t>(g_c);
            if (store_mode == kDwStoreAtomicAdd) {
                red_global_add_v2_f32_sm90a(ptr0, v00, v01);
            } else if (store_mode == kDwStoreAccum) {
                auto* p2 = reinterpret_cast<float2*>(ptr0);
                const float2 old = *p2;
                *p2 = make_float2(old.x + v00, old.y + v01);
            } else {
                *reinterpret_cast<float2*>(ptr0) = make_float2(v00, v01);
            }
        }
        if (g_r1 < m_dim) {
            float* ptr1 = dst_f32 +
                static_cast<std::size_t>(g_r1) * static_cast<std::size_t>(n_dim) +
                static_cast<std::size_t>(g_c);
            if (store_mode == kDwStoreAtomicAdd) {
                red_global_add_v2_f32_sm90a(ptr1, v10, v11);
            } else if (store_mode == kDwStoreAccum) {
                auto* p2 = reinterpret_cast<float2*>(ptr1);
                const float2 old = *p2;
                *p2 = make_float2(old.x + v10, old.y + v11);
            } else {
                *reinterpret_cast<float2*>(ptr1) = make_float2(v10, v11);
            }
        }
    }
}

template <int kBM, int kBN, int kStages, V8Fp8ElemType kAType, bool kAllowCluster>
__device__ __forceinline__ void run_1d1d_dw_wgmma_body_sm90a(
    std::uint8_t* smem_raw,
    const CUtensorMap& tma_a,
    const CUtensorMap& tma_b,
    const std::uint8_t* sfa_ue8m0,
    const std::uint8_t* sfb_ue8m0,
    float* dst_f32,
    int m_base,
    int n_base,
    int m_dim,
    int n_dim,
    int k_blocks_total,
    int kt_start,
    int kt_end,
    int store_mode,
    int cluster_size
) {
    constexpr int kNumMathWGs = kBM / 64;
    constexpr int kNumMathWarps = kNumMathWGs * 4;
    constexpr int kMathRegs = (kNumMathWGs == 2) ? 232 : 168;
    constexpr int kNumAccum = kBN / 2;
    constexpr std::uint32_t kTileABytes = static_cast<std::uint32_t>(kBM * kSm90aBK);
    constexpr std::uint32_t kTileBBytes = static_cast<std::uint32_t>(kBN * kSm90aBK);
    constexpr std::uint32_t kScBytes = static_cast<std::uint32_t>(64 * kBN * sizeof(__nv_bfloat16));

    const std::uint32_t sA_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_raw));
    const std::uint32_t sB_base = sA_base + static_cast<std::uint32_t>(kStages) * kTileABytes;
    std::uint8_t* sSFA =
        smem_raw + static_cast<std::size_t>(kStages) * (kTileABytes + kTileBBytes) + kScBytes;
    std::uint8_t* sSFB = sSFA + static_cast<std::size_t>(kStages) * kBM;
    const std::uint32_t mbar_base = static_cast<std::uint32_t>(
        __cvta_generic_to_shared(sSFB + static_cast<std::size_t>(kStages) * kBN)
    );
    const std::uint32_t full_mbar_base = mbar_base;
    const std::uint32_t empty_mbar_base = mbar_base + static_cast<std::uint32_t>(kStages) * 8U;

    const int tid = static_cast<int>(threadIdx.x);
    const int wg = tid >> 7;
    const bool use_mcast = kAllowCluster && (cluster_size > 1);
    const bool valid_m_tile = (m_base < m_dim);

    if (tid == 0) {
        prefetch_tensormap_sm90a(&tma_a);
        prefetch_tensormap_sm90a(&tma_b);
        const auto empty_count =
            static_cast<std::uint32_t>((use_mcast ? cluster_size : 1) * kNumMathWarps);
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
            const auto off = static_cast<std::uint32_t>(s) * 8U;
            mbarrier_init_sm90a(full_mbar_base + off, 1U);
            mbarrier_init_sm90a(empty_mbar_base + off, empty_count);
        }
        if (use_mcast) {
            fence_mbarrier_init_cluster_sm90a();
        } else {
            fence_proxy_async_cta_sm90a();
        }
    }
    if (use_mcast) {
        cluster_sync_sm90a();
    } else {
        __syncthreads();
    }

    if (wg == 0) {
        warpgroup_reg_dealloc_sm90a<40>();
        const std::uint32_t rank = use_mcast ? cluster_cta_rank_sm90a() : 0U;
        int stage = 0;
        std::uint32_t phase = 0U;
        for (int kb = kt_start; kb < kt_end; ++kb) {
            const auto stage_u = static_cast<std::uint32_t>(stage);
            mbarrier_wait_parity_sm90a(empty_mbar_base + stage_u * 8U, phase ^ 1U);
            if (tid < kBM) {
                const int g_row = m_base + tid;
                sSFA[stage * kBM + tid] = (g_row < m_dim)
                    ? sfa_ue8m0
                          [static_cast<std::size_t>(g_row) *
                               static_cast<std::size_t>(k_blocks_total) +
                           static_cast<std::size_t>(kb)]
                    : kV8Ue8m0One;
            }
            if (tid < kBN) {
                const int g_col = n_base + tid;
                sSFB[stage * kBN + tid] = (g_col < n_dim)
                    ? sfb_ue8m0
                          [static_cast<std::size_t>(g_col) *
                               static_cast<std::size_t>(k_blocks_total) +
                           static_cast<std::size_t>(kb)]
                    : kV8Ue8m0One;
            }
            named_bar_sync_sm90a<1, 128>();
            if (tid == 0) {
                const std::uint32_t dst_a = sA_base + stage_u * kTileABytes;
                const std::uint32_t dst_b = sB_base + stage_u * kTileBBytes;
                const std::uint32_t fmb = full_mbar_base + stage_u * 8U;
                const auto k_coord = static_cast<std::int32_t>(kb * kSm90aBK);
                const std::uint32_t tx_bytes =
                    valid_m_tile ? (kTileABytes + kTileBBytes) : kTileBBytes;
                mbarrier_arrive_expect_tx_sm90a(fmb, tx_bytes);
                if (valid_m_tile) {
                    tma_load_2d_cta_sm90a(
                        dst_a,
                        &tma_a,
                        k_coord,
                        static_cast<std::int32_t>(m_base),
                        fmb
                    );
                }
                if (use_mcast) {
                    if (rank == 0U) {
                        tma_load_2d_mcast_sm90a(
                            dst_b,
                            &tma_b,
                            k_coord,
                            static_cast<std::int32_t>(n_base),
                            fmb,
                            0x3U
                        );
                    }
                } else {
                    tma_load_2d_cta_sm90a(
                        dst_b,
                        &tma_b,
                        k_coord,
                        static_cast<std::int32_t>(n_base),
                        fmb
                    );
                }
            }
            if (++stage == kStages) {
                stage = 0;
                phase ^= 1U;
            }
        }
        if (use_mcast) {
            cluster_sync_sm90a();
        }
        pdl_launch_dependents_sm90a();
        return;
    }

    warpgroup_reg_alloc_sm90a<kMathRegs>();
    const int math_wg = wg - 1;
    const int local_tid = tid & 127;
    const int wg_warp = local_tid >> 5;
    const int lane = local_tid & 31;
    const int local_r0 = math_wg * 64 + wg_warp * 16 + (lane >> 2);
    const int local_r1 = local_r0 + 8;
    const int local_c_base = (lane & 3) * 2;

    float final_acc[kNumAccum];
    float wgmma_acc[kNumAccum];
#pragma unroll
    for (int i = 0; i < kNumAccum; ++i) {
        final_acc[i] = 0.0f;
        wgmma_acc[i] = 0.0f;
    }

    int stage = 0;
    std::uint32_t phase = 0U;
    for (int kb = kt_start; kb < kt_end; ++kb) {
        const auto stage_u = static_cast<std::uint32_t>(stage);
        mbarrier_wait_parity_sm90a(full_mbar_base + stage_u * 8U, phase);
        if (valid_m_tile) {
            const float sa0 = ue8m0_to_f32_sm90a(sSFA[stage * kBM + local_r0]);
            const float sa1 = ue8m0_to_f32_sm90a(sSFA[stage * kBM + local_r1]);
            const std::uint64_t desc_a = make_wgmma_desc_128b_sm90a(
                sA_base + stage_u * kTileABytes + static_cast<std::uint32_t>(math_wg) * 8192U
            );
            const std::uint64_t desc_b =
                make_wgmma_desc_128b_sm90a(sB_base + stage_u * kTileBBytes);
            wgmma_k128_step_sm90a<kBN, kAType>(wgmma_acc, desc_a, desc_b);

            // Promote FP32 BEFORE releasing stage so sSFB[stage] remains frozen.
            const std::uint8_t* sfb_stage = sSFB + stage * kBN;
#pragma unroll
            for (int i = 0; i < kBN / 8; ++i) {
                const int col0 = i * 8 + local_c_base;
                const std::uint16_t pair =
                    *reinterpret_cast<const std::uint16_t*>(sfb_stage + col0);
                const float sb0 = ue8m0_to_f32_sm90a(static_cast<std::uint8_t>(pair & 0xFFU));
                const float sb1 = ue8m0_to_f32_sm90a(static_cast<std::uint8_t>(pair >> 8U));
                final_acc[i * 4 + 0] = fmaf(wgmma_acc[i * 4 + 0], sa0 * sb0, final_acc[i * 4 + 0]);
                final_acc[i * 4 + 1] = fmaf(wgmma_acc[i * 4 + 1], sa0 * sb1, final_acc[i * 4 + 1]);
                final_acc[i * 4 + 2] = fmaf(wgmma_acc[i * 4 + 2], sa1 * sb0, final_acc[i * 4 + 2]);
                final_acc[i * 4 + 3] = fmaf(wgmma_acc[i * 4 + 3], sa1 * sb1, final_acc[i * 4 + 3]);
            }
        }

        const std::uint32_t emb = empty_mbar_base + stage_u * 8U;
        if (use_mcast) {
            if (lane < 2) {
                mbarrier_arrive_cluster_sm90a(emb, static_cast<std::uint32_t>(lane));
            }
        } else if (lane == 0) {
            mbarrier_arrive_cta_sm90a(emb);
        }
        if (++stage == kStages) {
            stage = 0;
            phase ^= 1U;
        }
    }

    if (valid_m_tile) {
        epilogue_dw_f32_sm90a<kBN>(
            final_acc,
            dst_f32,
            m_base,
            n_base,
            m_dim,
            n_dim,
            math_wg,
            wg_warp,
            lane,
            store_mode
        );
    }
    if (use_mcast) {
        cluster_sync_sm90a();
    }
    pdl_launch_dependents_sm90a();
}

#endif  // HYDRA3_V8_SM90A

// Deterministic Pass-2 fixed-order FP32 Split-K reduction for sm_90a 1D1D dW.
__global__ void __launch_bounds__(256) v8_fp8_dw_splitk_reduce_sm90a_kernel(
    const float* __restrict__ scratch_f32,
    float* __restrict__ d_out_f32,
    std::size_t mat_elems,
    int split_k,
    int accumulate_f32
) {
#if HYDRA3_V8_SM90A
    pdl_wait_sm90a();
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx < mat_elems) {
        float acc = (accumulate_f32 != 0) ? d_out_f32[idx] : 0.0f;
        for (int s = 0; s < split_k; ++s) {
            acc += scratch_f32[static_cast<std::size_t>(s) * mat_elems + idx];
        }
        d_out_f32[idx] = acc;
    }
    pdl_launch_dependents_sm90a();
#else
    (void)scratch_f32;
    (void)d_out_f32;
    (void)mat_elems;
    (void)split_k;
    (void)accumulate_f32;
    __trap();
#endif
}

// Hopper sm_90a warp-specialized 1D1D FP8 weight-gradient GEMM (dW = A @ B^T):
//   - <128, 128, 6>: 384 thr (WG0=40, WG1/2=232), 215,552 B SMEM (incl. sSFB[128]*6)
//   - <64,  64,  5>: 256 thr (WG0=40, WG1=168),    91,776 B SMEM (incl. sSFB[64]*5)
// Whole-BK=128 Split-K partitioning guarantees UE8M0 scale blocks are never split.
template <int kBM, int kBN, int kStages, V8Fp8ElemType kAType>
__global__ void
__launch_bounds__((1 + (kBM / 64)) * 128, (kBM == 64) ? 2 : 1) v8_fp8_gemm_1d1d_dw_sm90a_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const std::uint8_t* __restrict__ sfa_ue8m0,
    const std::uint8_t* __restrict__ sfb_ue8m0,
    float* __restrict__ dst_f32,
    int m_dim,
    int n_dim,
    int k_dim,
    int split_k,
    int store_mode,
    int cluster_size
) {
#if HYDRA3_V8_SM90A
    pdl_wait_sm90a();
    const int k_blocks_total = k_dim / kSm90aBK;
    const int sk = static_cast<int>(blockIdx.z);
    const int kt_start = (k_blocks_total * sk) / split_k;
    const int kt_end = (k_blocks_total * (sk + 1)) / split_k;
    if (kt_start >= kt_end) {
        pdl_launch_dependents_sm90a();
        return;
    }

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    float* slice_dst = (split_k > 1 && store_mode == kDwStoreOverwrite)
        ? (dst_f32 +
           static_cast<std::size_t>(sk) * static_cast<std::size_t>(m_dim) *
               static_cast<std::size_t>(n_dim))
        : dst_f32;
    run_1d1d_dw_wgmma_body_sm90a<kBM, kBN, kStages, kAType, true>(
        smem_raw,
        tma_a,
        tma_b,
        sfa_ue8m0,
        sfb_ue8m0,
        slice_dst,
        static_cast<int>(blockIdx.x) * kBM,
        static_cast<int>(blockIdx.y) * kBN,
        m_dim,
        n_dim,
        k_blocks_total,
        kt_start,
        kt_end,
        store_mode,
        cluster_size
    );
#else
    (void)tma_a;
    (void)tma_b;
    (void)sfa_ue8m0;
    (void)sfb_ue8m0;
    (void)dst_f32;
    (void)m_dim;
    (void)n_dim;
    (void)k_dim;
    (void)split_k;
    (void)store_mode;
    (void)cluster_size;
    __trap();
#endif
}

// Hopper sm_90a contiguous K-grouped 1D1D FP8 weight-gradient GEMM for Det-PhaseMoE.
// Expert buckets are strictly ceil_128-aligned (expert_offsets[0..E] % 128 == 0).
template <int kBM, int kBN, int kStages, V8Fp8ElemType kAType>
__global__ void
__launch_bounds__((1 + (kBM / 64)) * 128, (kBM == 64) ? 2 : 1) v8_fp8_k_grouped_gemm_1d1d_dw_sm90a_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const std::uint8_t* __restrict__ sfa_ue8m0,
    const std::uint8_t* __restrict__ sfb_ue8m0,
    float* __restrict__ d_out_f32,
    const std::int32_t* __restrict__ expert_offsets,
    int m_dim,
    int n_dim,
    int k_dim,
    int accumulate_f32
) {
#if HYDRA3_V8_SM90A
    constexpr int kNumThreads = (1 + (kBM / 64)) * 128;
    pdl_wait_sm90a();

    const int tid = static_cast<int>(threadIdx.x);
    const int m_base = static_cast<int>(blockIdx.x) * kBM;
    const int n_base = static_cast<int>(blockIdx.y) * kBN;
    const int expert_id = static_cast<int>(blockIdx.z);
    const int k_start = expert_offsets[expert_id];
    const int k_end = expert_offsets[expert_id + 1];
    float* expert_dst = d_out_f32 +
        static_cast<std::size_t>(expert_id) * static_cast<std::size_t>(m_dim) *
            static_cast<std::size_t>(n_dim);

    if (k_start >= k_end) {
        if (accumulate_f32 == 0) {
            const int total_pairs = (kBM * kBN) / 2;
            for (int idx = tid; idx < total_pairs; idx += kNumThreads) {
                const int r = (idx * 2) / kBN;
                const int c = (idx * 2) - r * kBN;
                const int g_r = m_base + r;
                const int g_c = n_base + c;
                if (g_r < m_dim && g_c < n_dim) {
                    *reinterpret_cast<float2*>(
                        expert_dst +
                        static_cast<std::size_t>(g_r) * static_cast<std::size_t>(n_dim) +
                        static_cast<std::size_t>(g_c)
                    ) = make_float2(0.0f, 0.0f);
                }
            }
        }
        pdl_launch_dependents_sm90a();
        return;
    }

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    run_1d1d_dw_wgmma_body_sm90a<kBM, kBN, kStages, kAType, false>(
        smem_raw,
        tma_a,
        tma_b,
        sfa_ue8m0,
        sfb_ue8m0,
        expert_dst,
        m_base,
        n_base,
        m_dim,
        n_dim,
        k_dim / kSm90aBK,
        k_start / kSm90aBK,
        k_end / kSm90aBK,
        (accumulate_f32 != 0) ? kDwStoreAccum : kDwStoreOverwrite,
        1
    );
#else
    (void)tma_a;
    (void)tma_b;
    (void)sfa_ue8m0;
    (void)sfb_ue8m0;
    (void)d_out_f32;
    (void)expert_offsets;
    (void)m_dim;
    (void)n_dim;
    (void)k_dim;
    (void)accumulate_f32;
    __trap();
#endif
}

template <int kBM, int kBN, int kStages>
void register_1d1d_dw_pair_sm90a() noexcept {
    constexpr std::size_t kSmem = sm90a_1d1d_dw_smem_bytes(kBM, kBN, kStages);
    sm90a_set_optin_smem(
        v8_fp8_gemm_1d1d_dw_sm90a_kernel<kBM, kBN, kStages, V8Fp8ElemType::E4M3>,
        kSmem
    );
    sm90a_set_optin_smem(
        v8_fp8_gemm_1d1d_dw_sm90a_kernel<kBM, kBN, kStages, V8Fp8ElemType::E5M2>,
        kSmem
    );
    sm90a_set_optin_smem(
        v8_fp8_k_grouped_gemm_1d1d_dw_sm90a_kernel<kBM, kBN, kStages, V8Fp8ElemType::E4M3>,
        kSmem
    );
    sm90a_set_optin_smem(
        v8_fp8_k_grouped_gemm_1d1d_dw_sm90a_kernel<kBM, kBN, kStages, V8Fp8ElemType::E5M2>,
        kSmem
    );
}

void ensure_1d1d_dw_sm90a_attrs(cudaStream_t stream) noexcept {
    static std::once_flag once;
    std::call_once(once, [stream]() {
        const bool capturing = sm90a_stream_is_capturing(stream);
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        const bool swapped =
            capturing && (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
        (void)cuInit(0U);
        register_1d1d_dw_pair_sm90a<128, 128, kSm90aStages128>();
        register_1d1d_dw_pair_sm90a<64, 64, kSm90aStages64>();
        if (swapped) {
            (void)cudaThreadExchangeStreamCaptureMode(&mode);
        }
    });
}

template <int kBM, int kBN, int kStages, V8Fp8ElemType kAType>
void dispatch_1d1d_dw_dense_sm90a(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    const V8DeviceCaps& caps,
    int split_k,
    cudaStream_t stream
) {
    CUtensorMap tma_a{};
    CUtensorMap tma_b{};
    if (!encode_tma_2d_fp8_swizzle128_sm90a(tma_a, v.a_fp8, cfg.k, cfg.m, kBM) ||
        !encode_tma_2d_fp8_swizzle128_sm90a(tma_b, v.b_fp8, cfg.k, cfg.n, kBN)) {
        throw std::invalid_argument("v8 sm_90a FP8 dW TMA descriptor encode failed");
    }
    const bool use_det_scratch =
        (split_k > 1) && cfg.deterministic_reduce && (v.splitk_scratch_f32 != nullptr);
    const std::size_t mat_elems = static_cast<std::size_t>(cfg.m) * static_cast<std::size_t>(cfg.n);
    auto* d_out_f32 = static_cast<float*>(v.d_out);
    float* kernel_dst = d_out_f32;
    int store_mode = cfg.accumulate_f32 ? kDwStoreAccum : kDwStoreOverwrite;
    if (split_k > 1) {
        if (use_det_scratch) {
            kernel_dst = v.splitk_scratch_f32;
            store_mode = kDwStoreOverwrite;
        } else {
            if (!cfg.accumulate_f32) {
                (void)cudaMemsetAsync(d_out_f32, 0, mat_elems * sizeof(float), stream);
            }
            store_mode = kDwStoreAtomicAdd;
        }
    }

    const int m_tiles = (cfg.m + kBM - 1) / kBM;
    const int n_tiles = (cfg.n + kBN - 1) / kBN;
    const bool use_cluster_2x1 = caps.supports_cluster_2x1 && (cfg.m >= 128) && (m_tiles >= 2) &&
        ((m_tiles * n_tiles * split_k) > caps.sm_count);
    const int cluster_x = use_cluster_2x1 ? 2 : 1;
    const int grid_x = use_cluster_2x1 ? (((m_tiles + 1) / 2) * 2) : m_tiles;
    const dim3 grid(
        static_cast<unsigned int>(grid_x),
        static_cast<unsigned int>(n_tiles),
        static_cast<unsigned int>(split_k)
    );
    const dim3 block(static_cast<unsigned int>((1 + (kBM / 64)) * 128), 1U, 1U);
    launch_sm90a_kernel_ex(
        v8_fp8_gemm_1d1d_dw_sm90a_kernel<kBM, kBN, kStages, kAType>,
        grid,
        block,
        sm90a_1d1d_dw_smem_bytes(kBM, kBN, kStages),
        stream,
        caps.supports_pdl,
        cluster_x,
        tma_a,
        tma_b,
        v.sfa_ue8m0,
        v.sfb_ue8m0,
        kernel_dst,
        cfg.m,
        cfg.n,
        cfg.k,
        split_k,
        store_mode,
        cluster_x
    );

    if (use_det_scratch) {
        const std::size_t blocks = (mat_elems + 255U) / 256U;
        launch_sm90a_kernel_ex(
            v8_fp8_dw_splitk_reduce_sm90a_kernel,
            dim3(static_cast<unsigned int>(blocks), 1U, 1U),
            dim3(256U, 1U, 1U),
            0U,
            stream,
            caps.supports_pdl,
            1,
            v.splitk_scratch_f32,
            d_out_f32,
            mat_elems,
            split_k,
            cfg.accumulate_f32 ? 1 : 0
        );
    }
}

template <int kBM, int kBN, int kStages, V8Fp8ElemType kAType>
void dispatch_1d1d_k_grouped_sm90a(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    const std::int32_t* expert_offsets,
    int num_experts,
    const V8DeviceCaps& caps,
    cudaStream_t stream
) {
    CUtensorMap tma_a{};
    CUtensorMap tma_b{};
    if (!encode_tma_2d_fp8_swizzle128_sm90a(tma_a, v.a_fp8, cfg.k, cfg.m, kBM) ||
        !encode_tma_2d_fp8_swizzle128_sm90a(tma_b, v.b_fp8, cfg.k, cfg.n, kBN)) {
        throw std::invalid_argument("v8 sm_90a FP8 K-grouped dW TMA descriptor encode failed");
    }
    const int m_tiles = (cfg.m + kBM - 1) / kBM;
    const int n_tiles = (cfg.n + kBN - 1) / kBN;
    const dim3 grid(
        static_cast<unsigned int>(m_tiles),
        static_cast<unsigned int>(n_tiles),
        static_cast<unsigned int>(num_experts)
    );
    const dim3 block(static_cast<unsigned int>((1 + (kBM / 64)) * 128), 1U, 1U);
    launch_sm90a_kernel_ex(
        v8_fp8_k_grouped_gemm_1d1d_dw_sm90a_kernel<kBM, kBN, kStages, kAType>,
        grid,
        block,
        sm90a_1d1d_dw_smem_bytes(kBM, kBN, kStages),
        stream,
        caps.supports_pdl,
        1,
        tma_a,
        tma_b,
        v.sfa_ue8m0,
        v.sfb_ue8m0,
        static_cast<float*>(v.d_out),
        expert_offsets,
        cfg.m,
        cfg.n,
        cfg.k,
        cfg.accumulate_f32 ? 1 : 0
    );
}

}  // namespace

void launch_v8_fp8_gemm_1d1d_dw_sm90a(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    cudaStream_t stream
) {
    if (cfg.m <= 0 || cfg.n <= 0 || cfg.k <= 0 || (cfg.m % 64) != 0 || (cfg.n % 64) != 0 ||
        (cfg.k % 128) != 0 || v.a_fp8 == nullptr || v.b_fp8 == nullptr || v.sfa_ue8m0 == nullptr ||
        v.sfb_ue8m0 == nullptr || v.d_out == nullptr) {
        return;
    }
    ensure_1d1d_dw_sm90a_attrs(stream);
    const V8DeviceCaps caps = query_v8_device_caps();
    const int k_blocks = cfg.k / kSm90aBK;
    int split_k = (cfg.split_k > 1) ? cfg.split_k : 1;
    if (split_k > k_blocks) {
        split_k = k_blocks;
    }
    const bool force_64 = ((cfg.m % 128) != 0) || ((cfg.n % 128) != 0);
    const bool use_small_64 = force_64 || ((cfg.m <= 768) && (cfg.n <= 768) && (split_k == 1));
    if (use_small_64) {
        if (cfg.a_type == V8Fp8ElemType::E5M2) {
            dispatch_1d1d_dw_dense_sm90a<64, 64, kSm90aStages64, V8Fp8ElemType::E5M2>(
                cfg,
                v,
                caps,
                split_k,
                stream
            );
        } else {
            dispatch_1d1d_dw_dense_sm90a<64, 64, kSm90aStages64, V8Fp8ElemType::E4M3>(
                cfg,
                v,
                caps,
                split_k,
                stream
            );
        }
    } else if (cfg.a_type == V8Fp8ElemType::E5M2) {
        dispatch_1d1d_dw_dense_sm90a<128, 128, kSm90aStages128, V8Fp8ElemType::E5M2>(
            cfg,
            v,
            caps,
            split_k,
            stream
        );
    } else {
        dispatch_1d1d_dw_dense_sm90a<128, 128, kSm90aStages128, V8Fp8ElemType::E4M3>(
            cfg,
            v,
            caps,
            split_k,
            stream
        );
    }
}

void launch_v8_fp8_k_grouped_gemm_1d1d_dw_sm90a(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    const std::int32_t* expert_offsets,
    int num_experts,
    cudaStream_t stream
) {
    if (cfg.m <= 0 || cfg.n <= 0 || cfg.k <= 0 || num_experts <= 0 || (cfg.m % 64) != 0 ||
        (cfg.n % 64) != 0 || (cfg.k % 128) != 0 || v.a_fp8 == nullptr || v.b_fp8 == nullptr ||
        v.sfa_ue8m0 == nullptr || v.sfb_ue8m0 == nullptr || v.d_out == nullptr ||
        expert_offsets == nullptr) {
        return;
    }
    ensure_1d1d_dw_sm90a_attrs(stream);
    const V8DeviceCaps caps = query_v8_device_caps();
    const bool force_64 = ((cfg.m % 128) != 0) || ((cfg.n % 128) != 0);
    const bool use_small_64 = force_64 || ((cfg.m <= 768) && (cfg.n <= 768));
    if (use_small_64) {
        if (cfg.a_type == V8Fp8ElemType::E5M2) {
            dispatch_1d1d_k_grouped_sm90a<64, 64, kSm90aStages64, V8Fp8ElemType::E5M2>(
                cfg,
                v,
                expert_offsets,
                num_experts,
                caps,
                stream
            );
        } else {
            dispatch_1d1d_k_grouped_sm90a<64, 64, kSm90aStages64, V8Fp8ElemType::E4M3>(
                cfg,
                v,
                expert_offsets,
                num_experts,
                caps,
                stream
            );
        }
    } else if (cfg.a_type == V8Fp8ElemType::E5M2) {
        dispatch_1d1d_k_grouped_sm90a<128, 128, kSm90aStages128, V8Fp8ElemType::E5M2>(
            cfg,
            v,
            expert_offsets,
            num_experts,
            caps,
            stream
        );
    } else {
        dispatch_1d1d_k_grouped_sm90a<128, 128, kSm90aStages128, V8Fp8ElemType::E4M3>(
            cfg,
            v,
            expert_offsets,
            num_experts,
            caps,
            stream
        );
    }
}

}  // namespace hydra3::kernels::v8::detail
