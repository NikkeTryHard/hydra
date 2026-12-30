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

#if HYDRA3_V8_SM90A

template <int kBM, int kBN>
__device__ __forceinline__ void epilogue_1d2d_sm90a(
    const float (&final_acc)[kBN / 2],
    __nv_bfloat16* sC,
    void* d_out,
    const __nv_bfloat16* bias_opt,
    int m_base,
    int n_base,
    int m_limit,
    int n_dim,
    int math_wg,
    int wg_warp,
    int lane,
    int local_tid,
    bool accumulate_f32
) {
    constexpr int kNumMathWGs = kBM / 64;
    constexpr int kNumMathThreads = kNumMathWGs * 128;
    constexpr int kColBlocks = kBN / 8;

    const int wg_row0 = wg_warp * 16 + (lane >> 2);
    const int wg_row1 = wg_row0 + 8;
    const int g_r0 = m_base + math_wg * 64 + wg_row0;
    const int g_r1 = m_base + math_wg * 64 + wg_row1;
    const int local_c_base = (lane & 3) * 2;

    if (accumulate_f32) {
        auto* out_f32 = static_cast<float*>(d_out);
#pragma unroll
        for (int i = 0; i < kColBlocks; ++i) {
            const int g_c = n_base + i * 8 + local_c_base;
            float b0 = 0.0f;
            float b1 = 0.0f;
            if (bias_opt != nullptr) {
                const float2 bf =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias_opt + g_c));
                b0 = bf.x;
                b1 = bf.y;
            }
            if (g_r0 < m_limit) {
                auto* p0 = reinterpret_cast<float2*>(
                    out_f32 + static_cast<std::size_t>(g_r0) * static_cast<std::size_t>(n_dim) +
                    static_cast<std::size_t>(g_c)
                );
                const float2 old0 = *p0;
                *p0 = make_float2(
                    old0.x + final_acc[i * 4 + 0] + b0,
                    old0.y + final_acc[i * 4 + 1] + b1
                );
            }
            if (g_r1 < m_limit) {
                auto* p1 = reinterpret_cast<float2*>(
                    out_f32 + static_cast<std::size_t>(g_r1) * static_cast<std::size_t>(n_dim) +
                    static_cast<std::size_t>(g_c)
                );
                const float2 old1 = *p1;
                *p1 = make_float2(
                    old1.x + final_acc[i * 4 + 2] + b0,
                    old1.y + final_acc[i * 4 + 3] + b1
                );
            }
        }
        return;
    }

    auto* out_bf16 = static_cast<__nv_bfloat16*>(d_out);
    constexpr int kChunksPerRow = kBN / 8;
    constexpr int kTotalChunks = 64 * kChunksPerRow;
#pragma unroll
    for (int wg_turn = 0; wg_turn < kNumMathWGs; ++wg_turn) {
        if (math_wg == wg_turn) {
#pragma unroll
            for (int i = 0; i < kColBlocks; ++i) {
                const int col = i * 8 + local_c_base;
                float b0 = 0.0f;
                float b1 = 0.0f;
                if (bias_opt != nullptr) {
                    const float2 bf = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(bias_opt + n_base + col)
                    );
                    b0 = bf.x;
                    b1 = bf.y;
                }
                *reinterpret_cast<__nv_bfloat162*>(sC + wg_row0 * kBN + col) =
                    __floats2bfloat162_rn(final_acc[i * 4 + 0] + b0, final_acc[i * 4 + 1] + b1);
                *reinterpret_cast<__nv_bfloat162*>(sC + wg_row1 * kBN + col) =
                    __floats2bfloat162_rn(final_acc[i * 4 + 2] + b0, final_acc[i * 4 + 3] + b1);
            }
            named_bar_sync_sm90a<3, 128>();
            const auto* sC_u4 = reinterpret_cast<const uint4*>(sC);
#pragma unroll
            for (int idx = local_tid; idx < kTotalChunks; idx += 128) {
                const int r = idx / kChunksPerRow;
                const int c8 = idx - r * kChunksPerRow;
                const int g_row = m_base + wg_turn * 64 + r;
                if (g_row < m_limit) {
                    const int g_col = n_base + c8 * 8;
                    *reinterpret_cast<uint4*>(
                        out_bf16 +
                        static_cast<std::size_t>(g_row) * static_cast<std::size_t>(n_dim) +
                        static_cast<std::size_t>(g_col)
                    ) = sC_u4[idx];
                }
            }
        }
        if constexpr (kNumMathWGs > 1) {
            named_bar_sync_sm90a<2, kNumMathThreads>();
        }
    }
}

template <int kBM, int kBN, int kStages, V8Fp8ElemType kAType, bool kAllowCluster>
__device__ __forceinline__ void run_1d2d_wgmma_body_sm90a(
    std::uint8_t* smem_raw,
    const CUtensorMap& tma_a,
    const CUtensorMap& tma_b,
    const std::uint8_t* sfa_ue8m0,
    const std::uint8_t* sfb_slice,
    const __nv_bfloat16* bias_slice,
    void* d_out,
    int m_base,
    int n_base,
    int b_row_base,
    int m_limit,
    int n_dim,
    int k_dim,
    bool is_dx,
    bool accumulate_f32,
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
    auto* sC = reinterpret_cast<__nv_bfloat16*>(
        smem_raw + static_cast<std::size_t>(kStages) * (kTileABytes + kTileBBytes)
    );
    std::uint8_t* sSFA = reinterpret_cast<std::uint8_t*>(sC) + kScBytes;
    const std::uint32_t mbar_base = static_cast<std::uint32_t>(
        __cvta_generic_to_shared(sSFA + static_cast<std::size_t>(kStages) * kBM)
    );
    const std::uint32_t full_mbar_base = mbar_base;
    const std::uint32_t empty_mbar_base = mbar_base + static_cast<std::uint32_t>(kStages) * 8U;

    const int tid = static_cast<int>(threadIdx.x);
    const int wg = tid >> 7;
    const bool use_mcast = kAllowCluster && (cluster_size > 1);
    const bool valid_m_tile = (m_base < m_limit);
    const int k_blocks = k_dim / kSm90aBK;
    const int n_blocks_128 = n_dim / 128;
    const int n_block_128 = n_base / 128;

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
        for (int kb = 0; kb < k_blocks; ++kb) {
            const auto stage_u = static_cast<std::uint32_t>(stage);
            mbarrier_wait_parity_sm90a(empty_mbar_base + stage_u * 8U, phase ^ 1U);
            if (tid < kBM) {
                const int g_row = m_base + tid;
                sSFA[stage * kBM + tid] = (g_row < m_limit)
                    ? sfa_ue8m0
                          [static_cast<std::size_t>(g_row) * static_cast<std::size_t>(k_blocks) +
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
                            static_cast<std::int32_t>(b_row_base),
                            fmb,
                            0x3U
                        );
                    }
                } else {
                    tma_load_2d_cta_sm90a(
                        dst_b,
                        &tma_b,
                        k_coord,
                        static_cast<std::int32_t>(b_row_base),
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

    float final_acc[kNumAccum];
    float wgmma_acc[kNumAccum];
#pragma unroll
    for (int i = 0; i < kNumAccum; ++i) {
        final_acc[i] = 0.0f;
        wgmma_acc[i] = 0.0f;
    }

    int stage = 0;
    std::uint32_t phase = 0U;
    for (int kb = 0; kb < k_blocks; ++kb) {
        const auto stage_u = static_cast<std::uint32_t>(stage);
        mbarrier_wait_parity_sm90a(full_mbar_base + stage_u * 8U, phase);
        const std::uint32_t emb = empty_mbar_base + stage_u * 8U;
        if (valid_m_tile) {
            const float sa0 = ue8m0_to_f32_sm90a(sSFA[stage * kBM + local_r0]);
            const float sa1 = ue8m0_to_f32_sm90a(sSFA[stage * kBM + local_r1]);
            const std::size_t sfb_idx = is_dx
                ? (static_cast<std::size_t>(kb) * static_cast<std::size_t>(n_blocks_128) +
                   static_cast<std::size_t>(n_block_128))
                : (static_cast<std::size_t>(n_block_128) * static_cast<std::size_t>(k_blocks) +
                   static_cast<std::size_t>(kb));
            const float sb = ue8m0_to_f32_sm90a(sfb_slice[sfb_idx]);
            const float sc0 = sa0 * sb;
            const float sc1 = sa1 * sb;

            const std::uint64_t desc_a = make_wgmma_desc_128b_sm90a(
                sA_base + stage_u * kTileABytes + static_cast<std::uint32_t>(math_wg) * 8192U
            );
            const std::uint64_t desc_b =
                make_wgmma_desc_128b_sm90a(sB_base + stage_u * kTileBBytes);
            wgmma_k128_step_sm90a<kBN, kAType>(wgmma_acc, desc_a, desc_b);

            if (use_mcast) {
                if (lane < 2) {
                    mbarrier_arrive_cluster_sm90a(emb, static_cast<std::uint32_t>(lane));
                }
            } else if (lane == 0) {
                mbarrier_arrive_cta_sm90a(emb);
            }

#pragma unroll
            for (int i = 0; i < kNumAccum; i += 4) {
                final_acc[i + 0] = fmaf(wgmma_acc[i + 0], sc0, final_acc[i + 0]);
                final_acc[i + 1] = fmaf(wgmma_acc[i + 1], sc0, final_acc[i + 1]);
                final_acc[i + 2] = fmaf(wgmma_acc[i + 2], sc1, final_acc[i + 2]);
                final_acc[i + 3] = fmaf(wgmma_acc[i + 3], sc1, final_acc[i + 3]);
            }
        } else if (use_mcast) {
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
        epilogue_1d2d_sm90a<kBM, kBN>(
            final_acc,
            sC,
            d_out,
            bias_slice,
            m_base,
            n_base,
            m_limit,
            n_dim,
            math_wg,
            wg_warp,
            lane,
            local_tid,
            accumulate_f32
        );
    }
    if (use_mcast) {
        cluster_sync_sm90a();
    }
    pdl_launch_dependents_sm90a();
}

#endif  // HYDRA3_V8_SM90A

// Hopper sm_90a warp-specialized 1D2D FP8 GEMM (Fwd / dX):
//   - <128, 128, 6>: 384 thr, minBlocks=1 (WG0=40, WG1/2=232), 214,784 B SMEM
//   - <64,  64,  5>: 256 thr, minBlocks=2 (WG0=40, WG1=168),    91,456 B SMEM (2 CTAs/SM)
// Explicit minBlocks lets ptxas resolve entry register count and honor setmaxnreg.
template <int kBM, int kBN, int kStages, V8Fp8ElemType kAType>
__global__ void
__launch_bounds__((1 + (kBM / 64)) * 128, (kBM == 64) ? 2 : 1) v8_fp8_gemm_1d2d_sm90a_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const std::uint8_t* __restrict__ sfa_ue8m0,
    const std::uint8_t* __restrict__ sfb_ue8m0,
    const __nv_bfloat16* __restrict__ bias_opt,
    void* __restrict__ d_out,
    int m_dim,
    int n_dim,
    int k_dim,
    int is_dx,
    int accumulate_f32,
    int cluster_size
) {
#if HYDRA3_V8_SM90A
    pdl_wait_sm90a();
    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    const int m_base = static_cast<int>(blockIdx.x) * kBM;
    const int n_base = static_cast<int>(blockIdx.y) * kBN;
    run_1d2d_wgmma_body_sm90a<kBM, kBN, kStages, kAType, true>(
        smem_raw,
        tma_a,
        tma_b,
        sfa_ue8m0,
        sfb_ue8m0,
        bias_opt,
        d_out,
        m_base,
        n_base,
        n_base,
        m_dim,
        n_dim,
        k_dim,
        is_dx != 0,
        accumulate_f32 != 0,
        cluster_size
    );
#else
    (void)tma_a;
    (void)tma_b;
    (void)sfa_ue8m0;
    (void)sfb_ue8m0;
    (void)bias_opt;
    (void)d_out;
    (void)m_dim;
    (void)n_dim;
    (void)k_dim;
    (void)is_dx;
    (void)accumulate_f32;
    (void)cluster_size;
    __trap();
#endif
}

// Hopper sm_90a contiguous M-grouped 1D2D FP8 GEMM for Det-PhaseMoE Fwd / dX.
// Expert buckets are strictly ceil_128-aligned (expert_offsets[0..E] % 128 == 0).
template <int kBM, int kBN, int kStages, V8Fp8ElemType kAType>
__global__ void
__launch_bounds__((1 + (kBM / 64)) * 128, (kBM == 64) ? 2 : 1) v8_fp8_m_grouped_gemm_1d2d_sm90a_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const std::uint8_t* __restrict__ sfa_ue8m0,
    const std::uint8_t* __restrict__ sfb_ue8m0,
    const __nv_bfloat16* __restrict__ bias_opt,
    void* __restrict__ d_out,
    const std::int32_t* __restrict__ expert_offsets,
    int num_experts,
    int m_dim,
    int n_dim,
    int k_dim,
    int is_dx,
    int accumulate_f32
) {
#if HYDRA3_V8_SM90A
    pdl_wait_sm90a();
    const int m_base = static_cast<int>(blockIdx.x) * kBM;
    int expert_id = -1;
    int m_end = 0;
    for (int e = 0; e < num_experts; ++e) {
        const int e_start = expert_offsets[e];
        const int e_end = expert_offsets[e + 1];
        if (m_base >= e_start && m_base < e_end) {
            expert_id = e;
            m_end = (e_end < m_dim) ? e_end : m_dim;
            break;
        }
    }
    if (expert_id < 0 || m_base >= m_end) {
        pdl_launch_dependents_sm90a();
        return;
    }

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    const int n_base = static_cast<int>(blockIdx.y) * kBN;
    const int k_blocks = k_dim / kSm90aBK;
    const int n_blocks_128 = n_dim / 128;
    const std::uint8_t* sfb_expert = sfb_ue8m0 +
        static_cast<std::size_t>(expert_id) * static_cast<std::size_t>(n_blocks_128) *
            static_cast<std::size_t>(k_blocks);
    const __nv_bfloat16* bias_expert = (bias_opt != nullptr)
        ? (bias_opt + static_cast<std::size_t>(expert_id) * static_cast<std::size_t>(n_dim))
        : nullptr;
    run_1d2d_wgmma_body_sm90a<kBM, kBN, kStages, kAType, false>(
        smem_raw,
        tma_a,
        tma_b,
        sfa_ue8m0,
        sfb_expert,
        bias_expert,
        d_out,
        m_base,
        n_base,
        expert_id * n_dim + n_base,
        m_end,
        n_dim,
        k_dim,
        is_dx != 0,
        accumulate_f32 != 0,
        1
    );
#else
    (void)tma_a;
    (void)tma_b;
    (void)sfa_ue8m0;
    (void)sfb_ue8m0;
    (void)bias_opt;
    (void)d_out;
    (void)expert_offsets;
    (void)num_experts;
    (void)m_dim;
    (void)n_dim;
    (void)k_dim;
    (void)is_dx;
    (void)accumulate_f32;
    __trap();
#endif
}

template <int kBM, int kBN, int kStages>
void register_1d2d_pair_sm90a() noexcept {
    constexpr std::size_t kSmem = sm90a_1d2d_smem_bytes(kBM, kBN, kStages);
    sm90a_set_optin_smem(
        v8_fp8_gemm_1d2d_sm90a_kernel<kBM, kBN, kStages, V8Fp8ElemType::E4M3>,
        kSmem
    );
    sm90a_set_optin_smem(
        v8_fp8_gemm_1d2d_sm90a_kernel<kBM, kBN, kStages, V8Fp8ElemType::E5M2>,
        kSmem
    );
    sm90a_set_optin_smem(
        v8_fp8_m_grouped_gemm_1d2d_sm90a_kernel<kBM, kBN, kStages, V8Fp8ElemType::E4M3>,
        kSmem
    );
    sm90a_set_optin_smem(
        v8_fp8_m_grouped_gemm_1d2d_sm90a_kernel<kBM, kBN, kStages, V8Fp8ElemType::E5M2>,
        kSmem
    );
}

void ensure_1d2d_sm90a_attrs(cudaStream_t stream) noexcept {
    static std::once_flag once;
    std::call_once(once, [stream]() {
        const bool capturing = sm90a_stream_is_capturing(stream);
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        const bool swapped =
            capturing && (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
        (void)cuInit(0U);
        register_1d2d_pair_sm90a<128, 128, kSm90aStages128>();
        register_1d2d_pair_sm90a<64, 64, kSm90aStages64>();
        if (swapped) {
            (void)cudaThreadExchangeStreamCaptureMode(&mode);
        }
    });
}

template <int kBM, int kBN, int kStages, V8Fp8ElemType kAType>
void dispatch_1d2d_dense_sm90a(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    const V8DeviceCaps& caps,
    cudaStream_t stream
) {
    CUtensorMap tma_a{};
    CUtensorMap tma_b{};
    if (!encode_tma_2d_fp8_swizzle128_sm90a(tma_a, v.a_fp8, cfg.k, cfg.m, kBM) ||
        !encode_tma_2d_fp8_swizzle128_sm90a(tma_b, v.b_fp8, cfg.k, cfg.n, kBN)) {
        throw std::invalid_argument("v8 sm_90a FP8 TMA descriptor encode failed");
    }
    const int m_tiles = (cfg.m + kBM - 1) / kBM;
    const int n_tiles = cfg.n / kBN;
    const bool use_cluster_2x1 = caps.supports_cluster_2x1 && (cfg.m >= 128) && (m_tiles >= 2) &&
        ((m_tiles * n_tiles) > caps.sm_count);
    const int cluster_x = use_cluster_2x1 ? 2 : 1;
    const int grid_x = use_cluster_2x1 ? (((m_tiles + 1) / 2) * 2) : m_tiles;
    const dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(n_tiles), 1U);
    const dim3 block(static_cast<unsigned int>((1 + (kBM / 64)) * 128), 1U, 1U);
    launch_sm90a_kernel_ex(
        v8_fp8_gemm_1d2d_sm90a_kernel<kBM, kBN, kStages, kAType>,
        grid,
        block,
        sm90a_1d2d_smem_bytes(kBM, kBN, kStages),
        stream,
        caps.supports_pdl,
        cluster_x,
        tma_a,
        tma_b,
        v.sfa_ue8m0,
        v.sfb_ue8m0,
        v.bias_opt,
        v.d_out,
        cfg.m,
        cfg.n,
        cfg.k,
        cfg.is_dx ? 1 : 0,
        cfg.accumulate_f32 ? 1 : 0,
        cluster_x
    );
}

template <int kBM, int kBN, int kStages, V8Fp8ElemType kAType>
void dispatch_1d2d_m_grouped_sm90a(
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
        !encode_tma_2d_fp8_swizzle128_sm90a(tma_b, v.b_fp8, cfg.k, num_experts * cfg.n, kBN)) {
        throw std::invalid_argument("v8 sm_90a FP8 M-grouped TMA descriptor encode failed");
    }
    const int m_tiles = (cfg.m + kBM - 1) / kBM;
    const int n_tiles = cfg.n / kBN;
    const dim3 grid(static_cast<unsigned int>(m_tiles), static_cast<unsigned int>(n_tiles), 1U);
    const dim3 block(static_cast<unsigned int>((1 + (kBM / 64)) * 128), 1U, 1U);
    launch_sm90a_kernel_ex(
        v8_fp8_m_grouped_gemm_1d2d_sm90a_kernel<kBM, kBN, kStages, kAType>,
        grid,
        block,
        sm90a_1d2d_smem_bytes(kBM, kBN, kStages),
        stream,
        caps.supports_pdl,
        1,
        tma_a,
        tma_b,
        v.sfa_ue8m0,
        v.sfb_ue8m0,
        v.bias_opt,
        v.d_out,
        expert_offsets,
        num_experts,
        cfg.m,
        cfg.n,
        cfg.k,
        cfg.is_dx ? 1 : 0,
        cfg.accumulate_f32 ? 1 : 0
    );
}

}  // namespace

void launch_v8_fp8_gemm_1d2d_sm90a(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    cudaStream_t s
) {
    if (cfg.m <= 0 || cfg.n <= 0 || cfg.k <= 0 || (cfg.n % 128) != 0 || (cfg.k % 128) != 0 ||
        v.a_fp8 == nullptr || v.b_fp8 == nullptr || v.sfa_ue8m0 == nullptr ||
        v.sfb_ue8m0 == nullptr || v.d_out == nullptr) {
        return;
    }
    ensure_1d2d_sm90a_attrs(s);
    const V8DeviceCaps caps = query_v8_device_caps();
    const bool use_small_64 = (cfg.m <= 2496) && (cfg.n <= 768);
    if (use_small_64) {
        if (cfg.a_type == V8Fp8ElemType::E5M2) {
            dispatch_1d2d_dense_sm90a<64, 64, kSm90aStages64, V8Fp8ElemType::E5M2>(cfg, v, caps, s);
        } else {
            dispatch_1d2d_dense_sm90a<64, 64, kSm90aStages64, V8Fp8ElemType::E4M3>(cfg, v, caps, s);
        }
    } else if (cfg.a_type == V8Fp8ElemType::E5M2) {
        dispatch_1d2d_dense_sm90a<128, 128, kSm90aStages128, V8Fp8ElemType::E5M2>(cfg, v, caps, s);
    } else {
        dispatch_1d2d_dense_sm90a<128, 128, kSm90aStages128, V8Fp8ElemType::E4M3>(cfg, v, caps, s);
    }
}

void launch_v8_fp8_m_grouped_gemm_1d2d_sm90a(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    const std::int32_t* expert_offsets,
    int num_experts,
    cudaStream_t stream
) {
    if (cfg.m <= 0 || cfg.n <= 0 || cfg.k <= 0 || num_experts <= 0 || (cfg.n % 128) != 0 ||
        (cfg.k % 128) != 0 || v.a_fp8 == nullptr || v.b_fp8 == nullptr || v.sfa_ue8m0 == nullptr ||
        v.sfb_ue8m0 == nullptr || v.d_out == nullptr || expert_offsets == nullptr) {
        return;
    }
    ensure_1d2d_sm90a_attrs(stream);
    const V8DeviceCaps caps = query_v8_device_caps();
    const bool use_small_64 = (cfg.m <= 2560) && (cfg.n <= 768);
    if (use_small_64) {
        if (cfg.a_type == V8Fp8ElemType::E5M2) {
            dispatch_1d2d_m_grouped_sm90a<64, 64, kSm90aStages64, V8Fp8ElemType::E5M2>(
                cfg,
                v,
                expert_offsets,
                num_experts,
                caps,
                stream
            );
        } else {
            dispatch_1d2d_m_grouped_sm90a<64, 64, kSm90aStages64, V8Fp8ElemType::E4M3>(
                cfg,
                v,
                expert_offsets,
                num_experts,
                caps,
                stream
            );
        }
    } else if (cfg.a_type == V8Fp8ElemType::E5M2) {
        dispatch_1d2d_m_grouped_sm90a<128, 128, kSm90aStages128, V8Fp8ElemType::E5M2>(
            cfg,
            v,
            expert_offsets,
            num_experts,
            caps,
            stream
        );
    } else {
        dispatch_1d2d_m_grouped_sm90a<128, 128, kSm90aStages128, V8Fp8ElemType::E4M3>(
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
