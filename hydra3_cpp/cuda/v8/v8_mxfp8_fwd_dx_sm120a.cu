#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>

#include "detail/v8_mxfp8_sm120a_common.cuh"
#include "hydra3/kernels/v8_arch_dispatch.cuh"
#include "hydra3/kernels/v8_ffn_moe.cuh"

namespace hydra3::kernels::v8 {

namespace {

struct Sm120FwdParams {
    const std::uint8_t* sfa;
    const std::uint8_t* sfb;
    const __nv_bfloat16* bias_opt;
    void* d_out;
    int m;
    int n;
    int k;
    bool out_f32;
    bool is_dx;
};

#if HYDRA3_V8_SM120A

struct Sm120SmemRing {
    std::uint32_t sA_base0;
    std::uint32_t sB_base0;
    std::uint32_t mbar_base;
    int prod_slot;
    int cons_slot;
};

template <int kStages, std::size_t kStageBytesA>
__device__ __forceinline__ Sm120SmemRing
init_ring_sm120a(std::uint8_t* smem_raw, const CUtensorMap* tma_a, const CUtensorMap* tma_b) {
    constexpr std::size_t kBytesA = static_cast<std::size_t>(kStages) * kStageBytesA;
    constexpr std::size_t kBytesB =
        static_cast<std::size_t>(kStages) * static_cast<std::size_t>(detail::kSm120StageBytesB);
    Sm120SmemRing ring{
        static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_raw)),
        static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_raw + kBytesA)),
        static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_raw + kBytesA + kBytesB)),
        0,
        0
    };
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (warp == 0 && detail::elect_one_sync_cta()) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
            detail::mbarrier_init_cta(
                ring.mbar_base +
                    static_cast<std::uint32_t>(s) *
                        static_cast<std::uint32_t>(sizeof(std::uint64_t)),
                1U
            );
        }
        detail::fence_proxy_async_cta();
        detail::prefetch_tensormap_cta(tma_a);
        detail::prefetch_tensormap_cta(tma_b);
    }
    __syncthreads();
    return ring;
}

template <int kStages>
__device__ __forceinline__ void inval_ring_sm120a(const Sm120SmemRing& ring) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (warp == 0 && detail::elect_one_sync_cta()) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
            detail::mbarrier_inval_cta(
                ring.mbar_base +
                static_cast<std::uint32_t>(s) * static_cast<std::uint32_t>(sizeof(std::uint64_t))
            );
        }
    }
}

template <int kBM, int kScaleBlkK>
__device__ __forceinline__ std::uint32_t load_sfa_reg_sm120a(
    const std::uint8_t* __restrict__ sfa,
    int m_base,
    int warp_m,
    int lane,
    int kt,
    int M,
    int K
) {
    const int row_local =
        (kBM == 128) ? detail::sfa_lane_m_row(lane) : (((lane & 1) * 8) + (lane >> 2));
    const int gr = m_base + warp_m + row_local;
    if (gr >= M) {
        return detail::pack_ue8m0_1x128_broadcast(kV8Ue8m0One);
    }
    if constexpr (kScaleBlkK == 32) {
        const std::size_t off = static_cast<std::size_t>(gr) * static_cast<std::size_t>(K >> 5) +
            static_cast<std::size_t>(kt * 2);
        return static_cast<std::uint32_t>(__ldg(sfa + off)) |
            (static_cast<std::uint32_t>(__ldg(sfa + off + 1U)) << 8U);
    } else {
        const std::size_t off = static_cast<std::size_t>(gr) * static_cast<std::size_t>(K >> 7) +
            static_cast<std::size_t>(kt >> 1);
        return detail::pack_ue8m0_1x128_broadcast(__ldg(sfa + off));
    }
}

template <int kScaleBlkK>
__device__ __forceinline__ std::uint32_t load_sfb_reg_sm120a(
    const std::uint8_t* __restrict__ sfb,
    int gn,
    int kt,
    int N,
    int K,
    bool is_dx
) {
    if (gn >= N) {
        return detail::pack_ue8m0_1x128_broadcast(kV8Ue8m0One);
    }
    if constexpr (kScaleBlkK == 32) {
        const std::size_t off = static_cast<std::size_t>(gn) * static_cast<std::size_t>(K >> 5) +
            static_cast<std::size_t>(kt * 2);
        return static_cast<std::uint32_t>(__ldg(sfb + off)) |
            (static_cast<std::uint32_t>(__ldg(sfb + off + 1U)) << 8U);
    } else {
        const std::size_t off = detail::sfb_1x128_scale_index(gn, kt, N, K, is_dx);
        return detail::pack_ue8m0_1x128_broadcast(__ldg(sfb + off));
    }
}

template <V8Fp8ElemType kAType, int kMTilesWarp, int kKs, int kPairMod>
__device__ __forceinline__ void mma_pair_warp_sm120a(
    float (&acc)[kMTilesWarp][8][4],
    int pair,
    const std::uint32_t (&a_reg)[kMTilesWarp][4],
    const std::uint32_t (&b_reg)[4],
    std::uint32_t sfa_reg,
    std::uint32_t sfb_use
) {
    constexpr int kTB0 = kPairMod * 2;
    constexpr int kTB1 = kPairMod * 2 + 1;
    auto& c00 = acc[0][pair * 2 + 0];
    auto& c01 = acc[0][pair * 2 + 1];
    detail::mma_mxfp8_m16n8k32<kAType, V8Fp8ElemType::E4M3, kKs, 0, kKs, kTB0>(
        c00[0],
        c00[1],
        c00[2],
        c00[3],
        a_reg[0][0],
        a_reg[0][1],
        a_reg[0][2],
        a_reg[0][3],
        b_reg[0],
        b_reg[1],
        sfa_reg,
        sfb_use
    );
    detail::mma_mxfp8_m16n8k32<kAType, V8Fp8ElemType::E4M3, kKs, 0, kKs, kTB1>(
        c01[0],
        c01[1],
        c01[2],
        c01[3],
        a_reg[0][0],
        a_reg[0][1],
        a_reg[0][2],
        a_reg[0][3],
        b_reg[2],
        b_reg[3],
        sfa_reg,
        sfb_use
    );
    if constexpr (kMTilesWarp == 2) {
        auto& c10 = acc[1][pair * 2 + 0];
        auto& c11 = acc[1][pair * 2 + 1];
        detail::mma_mxfp8_m16n8k32<kAType, V8Fp8ElemType::E4M3, kKs, 1, kKs, kTB0>(
            c10[0],
            c10[1],
            c10[2],
            c10[3],
            a_reg[1][0],
            a_reg[1][1],
            a_reg[1][2],
            a_reg[1][3],
            b_reg[0],
            b_reg[1],
            sfa_reg,
            sfb_use
        );
        detail::mma_mxfp8_m16n8k32<kAType, V8Fp8ElemType::E4M3, kKs, 1, kKs, kTB1>(
            c11[0],
            c11[1],
            c11[2],
            c11[3],
            a_reg[1][0],
            a_reg[1][1],
            a_reg[1][2],
            a_reg[1][3],
            b_reg[2],
            b_reg[3],
            sfa_reg,
            sfb_use
        );
    }
}

template <int kBM, int kStages, V8Fp8ElemType kAType, int kScaleBlkK>
__device__ __forceinline__ void run_mxfp8_tile_sm120a(
    const CUtensorMap* tma_a,
    const CUtensorMap* tma_b,
    const Sm120FwdParams& p,
    Sm120SmemRing& ring,
    int m_row_start,
    int b_tma_row_start,
    int n_col_start,
    int m_limit,
    const std::uint8_t* sfb_ptr
) {
    constexpr int kMTilesWarp = (kBM == 128) ? 2 : 1;
    constexpr std::uint32_t kStageBytesA = static_cast<std::uint32_t>(kBM * detail::kSm120TileK);
    constexpr std::uint32_t kStageBytesB = static_cast<std::uint32_t>(detail::kSm120StageBytesB);
    constexpr std::uint32_t kTxBytes = kStageBytesA + kStageBytesB;
    constexpr int kPrefetch = kStages - 1;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp >> 1) * (kMTilesWarp * 16);
    const int warp_n = (warp & 1) * 64;
    const int k_tiles = p.k / detail::kSm120TileK;

    auto issue_ab = [&](int slot, int kt) {
        const int s = slot % kStages;
        const std::uint32_t mbar_s = ring.mbar_base +
            static_cast<std::uint32_t>(s) * static_cast<std::uint32_t>(sizeof(std::uint64_t));
        const std::int32_t k_coord = static_cast<std::int32_t>(kt * detail::kSm120TileK);
        detail::mbarrier_arrive_expect_tx_cta(mbar_s, kTxBytes);
        detail::tma_load_2d_cta(
            ring.sA_base0 + static_cast<std::uint32_t>(s) * kStageBytesA,
            tma_a,
            k_coord,
            static_cast<std::int32_t>(m_row_start),
            mbar_s
        );
        detail::tma_load_2d_cta(
            ring.sB_base0 + static_cast<std::uint32_t>(s) * kStageBytesB,
            tma_b,
            k_coord,
            static_cast<std::int32_t>(b_tma_row_start),
            mbar_s
        );
    };

    if (warp == 0 && detail::elect_one_sync_cta()) {
#pragma unroll
        for (int pt = 0; pt < kPrefetch; ++pt) {
            if (pt < k_tiles) {
                issue_ab(ring.prod_slot + pt, pt);
            }
        }
    }
    ring.prod_slot += (kPrefetch < k_tiles) ? kPrefetch : k_tiles;

    float acc[kMTilesWarp][8][4];
#pragma unroll
    for (int mi = 0; mi < kMTilesWarp; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) << 3) + (lane & 7);
    const int b_lane_c = (lane >> 3) & 1;
    const int gn0 = n_col_start + warp_n + detail::sfb_lane_n_col(lane);

    for (int kt = 0; kt < k_tiles; ++kt) {
        if (kt + kPrefetch < k_tiles) {
            if (warp == 0 && detail::elect_one_sync_cta()) {
                issue_ab(ring.prod_slot, kt + kPrefetch);
            }
            ++ring.prod_slot;
        }
        const int cur_s = ring.cons_slot % kStages;
        const auto cur_phase = static_cast<std::uint32_t>((ring.cons_slot / kStages) & 1);
        ++ring.cons_slot;

        detail::mbarrier_wait_parity_cta(
            ring.mbar_base +
                static_cast<std::uint32_t>(cur_s) *
                    static_cast<std::uint32_t>(sizeof(std::uint64_t)),
            cur_phase
        );
        const std::uint32_t cur_sA =
            ring.sA_base0 + static_cast<std::uint32_t>(cur_s) * kStageBytesA;
        const std::uint32_t cur_sB =
            ring.sB_base0 + static_cast<std::uint32_t>(cur_s) * kStageBytesB;
        const std::uint32_t sfa_reg = load_sfa_reg_sm120a<kBM, kScaleBlkK>(
            p.sfa,
            m_row_start,
            warp_m,
            lane,
            kt,
            m_limit,
            p.k
        );
        const std::uint32_t sfb0 =
            load_sfb_reg_sm120a<kScaleBlkK>(sfb_ptr, gn0, kt, p.n, p.k, p.is_dx);
        const std::uint32_t sfb1 =
            load_sfb_reg_sm120a<kScaleBlkK>(sfb_ptr, gn0 + 32, kt, p.n, p.k, p.is_dx);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_chunk = ks * 2;
            std::uint32_t a_reg[kMTilesWarp][4];
#pragma unroll
            for (int mi = 0; mi < kMTilesWarp; ++mi) {
                const int r = warp_m + mi * 16 + a_lane_r;
                const int c_sw = detail::compute_swizzle_64b_chunk(r, k_chunk + a_lane_c);
                detail::ldmatrix_x4_cta(
                    a_reg[mi][0],
                    a_reg[mi][1],
                    a_reg[mi][2],
                    a_reg[mi][3],
                    cur_sA + static_cast<std::uint32_t>(r * detail::kSm120TileK + (c_sw << 4))
                );
            }
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int n_row = warp_n + pair * 16 + b_lane_r;
                const int c_sw = detail::compute_swizzle_64b_chunk(n_row, k_chunk + b_lane_c);
                std::uint32_t b_reg[4];
                detail::ldmatrix_x4_cta(
                    b_reg[0],
                    b_reg[1],
                    b_reg[2],
                    b_reg[3],
                    cur_sB + static_cast<std::uint32_t>(n_row * detail::kSm120TileK + (c_sw << 4))
                );
                const std::uint32_t sfb_use = (pair < 2) ? sfb0 : sfb1;
                if (ks == 0) {
                    if ((pair & 1) == 0) {
                        mma_pair_warp_sm120a<kAType, kMTilesWarp, 0, 0>(
                            acc,
                            pair,
                            a_reg,
                            b_reg,
                            sfa_reg,
                            sfb_use
                        );
                    } else {
                        mma_pair_warp_sm120a<kAType, kMTilesWarp, 0, 1>(
                            acc,
                            pair,
                            a_reg,
                            b_reg,
                            sfa_reg,
                            sfb_use
                        );
                    }
                } else if ((pair & 1) == 0) {
                    mma_pair_warp_sm120a<kAType, kMTilesWarp, 1, 0>(
                        acc,
                        pair,
                        a_reg,
                        b_reg,
                        sfa_reg,
                        sfb_use
                    );
                } else {
                    mma_pair_warp_sm120a<kAType, kMTilesWarp, 1, 1>(
                        acc,
                        pair,
                        a_reg,
                        b_reg,
                        sfa_reg,
                        sfb_use
                    );
                }
            }
        }
        __syncthreads();
    }

    const int g_row = lane >> 2;
    const int g_col = (lane & 3) * 2;
#pragma unroll
    for (int mi = 0; mi < kMTilesWarp; ++mi) {
        const int r0 = m_row_start + warp_m + mi * 16 + g_row;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c = n_col_start + warp_n + ni * 8 + g_col;
            if (c >= p.n) {
                continue;
            }
            float v0 = acc[mi][ni][0];
            float v1 = acc[mi][ni][1];
            float v2 = acc[mi][ni][2];
            float v3 = acc[mi][ni][3];
            if (p.bias_opt != nullptr) {
                const float2 bf = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(p.bias_opt + c))
                );
                v0 += bf.x;
                v1 += bf.y;
                v2 += bf.x;
                v3 += bf.y;
            }
            const std::size_t off0 = static_cast<std::size_t>(r0) * static_cast<std::size_t>(p.n) +
                static_cast<std::size_t>(c);
            const std::size_t off1 = static_cast<std::size_t>(r1) * static_cast<std::size_t>(p.n) +
                static_cast<std::size_t>(c);
            if (p.out_f32) {
                auto* dst = static_cast<float*>(p.d_out);
                if (r0 < m_limit) {
                    const float2 old0 = *reinterpret_cast<const float2*>(dst + off0);
                    *reinterpret_cast<float2*>(dst + off0) = make_float2(old0.x + v0, old0.y + v1);
                }
                if (r1 < m_limit) {
                    const float2 old1 = *reinterpret_cast<const float2*>(dst + off1);
                    *reinterpret_cast<float2*>(dst + off1) = make_float2(old1.x + v2, old1.y + v3);
                }
            } else {
                auto* dst = static_cast<__nv_bfloat16*>(p.d_out);
                if (r0 < m_limit) {
                    *reinterpret_cast<__nv_bfloat162*>(dst + off0) = __floats2bfloat162_rn(v0, v1);
                }
                if (r1 < m_limit) {
                    *reinterpret_cast<__nv_bfloat162*>(dst + off1) = __floats2bfloat162_rn(v2, v3);
                }
            }
        }
    }
}

#endif  // HYDRA3_V8_SM120A

template <int kStages, V8Fp8ElemType kAType, int kScaleBlkK>
__global__ __launch_bounds__(256, 1) void v8_mxfp8_gemm_1x32_sm120a_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    Sm120FwdParams p
) {
#if HYDRA3_V8_SM120A
    detail::pdl_wait_dev();
    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    Sm120SmemRing ring =
        init_ring_sm120a<kStages, detail::kSm120StageBytesA128>(smem_raw, &tma_a, &tma_b);
    const int m_tiles = (p.m + 127) / 128;
    const int n_tiles = (p.n + 127) / 128;
    const int total = m_tiles * n_tiles;
    for (int t = static_cast<int>(blockIdx.x); t < total; t += static_cast<int>(gridDim.x)) {
        int mt = 0;
        int nt = 0;
        detail::compute_persistent_swizzled_tile(t, m_tiles, n_tiles, 8, mt, nt);
        run_mxfp8_tile_sm120a<128, kStages, kAType, kScaleBlkK>(
            &tma_a,
            &tma_b,
            p,
            ring,
            mt * 128,
            nt * 128,
            nt * 128,
            p.m,
            p.sfb
        );
    }
    inval_ring_sm120a<kStages>(ring);
    detail::pdl_launch_dependents_dev();
#else
    (void)tma_a;
    (void)tma_b;
    (void)p;
    __trap();
#endif
}

template <V8Fp8ElemType kAType, int kScaleBlkK>
__global__ __launch_bounds__(256, 1) void v8_mxfp8_gemm_dx_sm120a_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    Sm120FwdParams p
) {
#if HYDRA3_V8_SM120A
    constexpr int kStages = 4;
    detail::pdl_wait_dev();
    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    Sm120SmemRing ring =
        init_ring_sm120a<kStages, detail::kSm120StageBytesA128>(smem_raw, &tma_a, &tma_b);
    const int m_tiles = (p.m + 127) / 128;
    const int n_tiles = (p.n + 127) / 128;
    const int total = m_tiles * n_tiles;
    for (int t = static_cast<int>(blockIdx.x); t < total; t += static_cast<int>(gridDim.x)) {
        int mt = 0;
        int nt = 0;
        detail::compute_persistent_swizzled_tile(t, m_tiles, n_tiles, 8, mt, nt);
        run_mxfp8_tile_sm120a<128, kStages, kAType, kScaleBlkK>(
            &tma_a,
            &tma_b,
            p,
            ring,
            mt * 128,
            nt * 128,
            nt * 128,
            p.m,
            p.sfb
        );
    }
    inval_ring_sm120a<kStages>(ring);
    detail::pdl_launch_dependents_dev();
#else
    (void)tma_a;
    (void)tma_b;
    (void)p;
    __trap();
#endif
}

template <V8Fp8ElemType kAType, int kScaleBlkK>
__global__ __launch_bounds__(256, 2) void v8_mxfp8_gemm_smallm_sm120a_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    Sm120FwdParams p
) {
#if HYDRA3_V8_SM120A
    constexpr int kStages = 3;
    detail::pdl_wait_dev();
    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    Sm120SmemRing ring =
        init_ring_sm120a<kStages, detail::kSm120StageBytesA64>(smem_raw, &tma_a, &tma_b);
    const int m_tiles = (p.m + 63) / 64;
    const int n_tiles = (p.n + 127) / 128;
    const int total = m_tiles * n_tiles;
    for (int t = static_cast<int>(blockIdx.x); t < total; t += static_cast<int>(gridDim.x)) {
        int mt = 0;
        int nt = 0;
        detail::compute_persistent_swizzled_tile(t, m_tiles, n_tiles, 4, mt, nt);
        run_mxfp8_tile_sm120a<64, kStages, kAType, kScaleBlkK>(
            &tma_a,
            &tma_b,
            p,
            ring,
            mt * 64,
            nt * 128,
            nt * 128,
            p.m,
            p.sfb
        );
    }
    inval_ring_sm120a<kStages>(ring);
    detail::pdl_launch_dependents_dev();
#else
    (void)tma_a;
    (void)tma_b;
    (void)p;
    __trap();
#endif
}

template <V8Fp8ElemType kAType, int kScaleBlkK>
__global__ __launch_bounds__(256, 1) void v8_mxfp8_m_grouped_gemm_1x32_sm120a_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b_stacked,
    const std::int32_t* __restrict__ expert_offsets,
    int num_experts,
    Sm120FwdParams p
) {
#if HYDRA3_V8_SM120A
    constexpr int kStages = 4;
    detail::pdl_wait_dev();
    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    Sm120SmemRing ring =
        init_ring_sm120a<kStages, detail::kSm120StageBytesA128>(smem_raw, &tma_a, &tma_b_stacked);
    const int n_tiles = (p.n + 127) / 128;
    const int total_tiles = (static_cast<int>(expert_offsets[num_experts]) / 128) * n_tiles;
    for (int t = static_cast<int>(blockIdx.x); t < total_tiles; t += static_cast<int>(gridDim.x)) {
        const int global_mt = t / n_tiles;
        const int nt = t - global_mt * n_tiles;
        const int row_start = global_mt * 128;
        int eid = 0;
        for (int e = 0; e < num_experts; ++e) {
            if (row_start >= static_cast<int>(expert_offsets[e]) &&
                row_start < static_cast<int>(expert_offsets[e + 1])) {
                eid = e;
                break;
            }
        }
        const int expert_end = static_cast<int>(expert_offsets[eid + 1]);
        const std::size_t sfb_off = (kScaleBlkK == 32) ? static_cast<std::size_t>(eid) *
                static_cast<std::size_t>(p.n) * static_cast<std::size_t>(p.k >> 5)
                                                       : static_cast<std::size_t>(eid) *
                static_cast<std::size_t>(p.n >> 7) * static_cast<std::size_t>(p.k >> 7);
        run_mxfp8_tile_sm120a<128, kStages, kAType, kScaleBlkK>(
            &tma_a,
            &tma_b_stacked,
            p,
            ring,
            row_start,
            eid * p.n + nt * 128,
            nt * 128,
            expert_end,
            p.sfb + sfb_off
        );
    }
    inval_ring_sm120a<kStages>(ring);
    detail::pdl_launch_dependents_dev();
#else
    (void)tma_a;
    (void)tma_b_stacked;
    (void)expert_offsets;
    (void)num_experts;
    (void)p;
    __trap();
#endif
}

template <typename Fn>
void set_sm120_optin_smem(Fn fn, int smem_bytes) noexcept {
    if (smem_bytes > 48 * 1024) {
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    }
}

template <V8Fp8ElemType kAType, int kScaleBlkK>
void register_fwd_dx_sm120a_pair() noexcept {
    set_sm120_optin_smem(
        v8_mxfp8_gemm_1x32_sm120a_kernel<4, kAType, kScaleBlkK>,
        detail::kSm120SmemBytes4s
    );
    set_sm120_optin_smem(
        v8_mxfp8_gemm_1x32_sm120a_kernel<5, kAType, kScaleBlkK>,
        detail::kSm120SmemBytes5s
    );
    set_sm120_optin_smem(
        v8_mxfp8_gemm_dx_sm120a_kernel<kAType, kScaleBlkK>,
        detail::kSm120SmemBytes4s
    );
    set_sm120_optin_smem(
        v8_mxfp8_m_grouped_gemm_1x32_sm120a_kernel<kAType, kScaleBlkK>,
        detail::kSm120SmemBytes4s
    );
}

void ensure_sm120_fwd_attrs(cudaStream_t stream) noexcept {
    static std::once_flag once;
    std::call_once(once, [stream]() {
        const bool capturing = detail::sm120a_stream_is_capturing(stream);
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        const bool swapped =
            capturing && (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
        register_fwd_dx_sm120a_pair<V8Fp8ElemType::E4M3, 32>();
        register_fwd_dx_sm120a_pair<V8Fp8ElemType::E5M2, 32>();
        register_fwd_dx_sm120a_pair<V8Fp8ElemType::E4M3, 128>();
        register_fwd_dx_sm120a_pair<V8Fp8ElemType::E5M2, 128>();
        if (swapped) {
            (void)cudaThreadExchangeStreamCaptureMode(&mode);
        }
    });
}

template <int kStages, int kScaleBlkK>
void dispatch_1x32_sm120a(
    V8Fp8ElemType a_type,
    const CUtensorMap& tma_a,
    const CUtensorMap& tma_b,
    const Sm120FwdParams& p,
    unsigned int gx,
    cudaStream_t stream
) noexcept {
    constexpr auto kSmem = static_cast<std::size_t>(
        (kStages == 5) ? detail::kSm120SmemBytes5s : detail::kSm120SmemBytes4s
    );
    if (a_type == V8Fp8ElemType::E5M2) {
        v8_mxfp8_gemm_1x32_sm120a_kernel<kStages, V8Fp8ElemType::E5M2, kScaleBlkK>
            <<<gx, 256U, kSmem, stream>>>(tma_a, tma_b, p);
    } else {
        v8_mxfp8_gemm_1x32_sm120a_kernel<kStages, V8Fp8ElemType::E4M3, kScaleBlkK>
            <<<gx, 256U, kSmem, stream>>>(tma_a, tma_b, p);
    }
}

template <int kScaleBlkK>
void launch_fwd_dx_sm120a_impl(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    cudaStream_t stream
) {
    ensure_sm120_fwd_attrs(stream);
    const V8DeviceCaps caps = query_v8_device_caps();
    const int num_sms = (caps.sm_count > 0) ? caps.sm_count : 48;
    const bool use_small_m = (!cfg.is_dx) && (cfg.m <= 64);
    CUtensorMap tma_a{};
    CUtensorMap tma_b{};
    if (!detail::encode_tma_2d_u8_sm120a(
            tma_a,
            v.a_fp8,
            static_cast<std::uint64_t>(cfg.k),
            static_cast<std::uint64_t>(cfg.m),
            64U,
            use_small_m ? 64U : 128U,
            CU_TENSOR_MAP_SWIZZLE_64B
        ) ||
        !detail::encode_tma_2d_u8_sm120a(
            tma_b,
            v.b_fp8,
            static_cast<std::uint64_t>(cfg.k),
            static_cast<std::uint64_t>(cfg.n),
            64U,
            128U,
            CU_TENSOR_MAP_SWIZZLE_64B
        )) {
        throw std::invalid_argument("v8 sm_120a MXFP8 TMA descriptor encode failed");
    }

    const Sm120FwdParams p{
        v.sfa_ue8m0,
        v.sfb_ue8m0,
        cfg.is_dx ? nullptr : v.bias_opt,
        v.d_out,
        cfg.m,
        cfg.n,
        cfg.k,
        cfg.accumulate_f32,
        cfg.is_dx
    };
    if (cfg.is_dx) {
        const int tiles = ((cfg.m + 127) / 128) * ((cfg.n + 127) / 128);
        const int gx = (tiles < num_sms) ? tiles : num_sms;
        constexpr int kSmem = detail::kSm120SmemBytes4s;
        if (cfg.a_type == V8Fp8ElemType::E5M2) {
            v8_mxfp8_gemm_dx_sm120a_kernel<V8Fp8ElemType::E5M2, kScaleBlkK>
                <<<static_cast<unsigned int>(gx), 256U, static_cast<std::size_t>(kSmem), stream>>>(
                    tma_a,
                    tma_b,
                    p
                );
        } else {
            v8_mxfp8_gemm_dx_sm120a_kernel<V8Fp8ElemType::E4M3, kScaleBlkK>
                <<<static_cast<unsigned int>(gx), 256U, static_cast<std::size_t>(kSmem), stream>>>(
                    tma_a,
                    tma_b,
                    p
                );
        }
        return;
    }
    if (use_small_m) {
        const int tiles = ((cfg.m + 63) / 64) * ((cfg.n + 127) / 128);
        const int cap = num_sms * 2;
        const int gx = (tiles < cap) ? tiles : cap;
        constexpr auto kSmallSmem = static_cast<std::size_t>(detail::kSm120SmemBytesSmall3s);
        if (cfg.a_type == V8Fp8ElemType::E5M2) {
            v8_mxfp8_gemm_smallm_sm120a_kernel<V8Fp8ElemType::E5M2, kScaleBlkK>
                <<<static_cast<unsigned int>(gx), 256U, kSmallSmem, stream>>>(tma_a, tma_b, p);
        } else {
            v8_mxfp8_gemm_smallm_sm120a_kernel<V8Fp8ElemType::E4M3, kScaleBlkK>
                <<<static_cast<unsigned int>(gx), 256U, kSmallSmem, stream>>>(tma_a, tma_b, p);
        }
        return;
    }
    const int tiles = ((cfg.m + 127) / 128) * ((cfg.n + 127) / 128);
    const auto gx = static_cast<unsigned int>((tiles < num_sms) ? tiles : num_sms);
    if (cfg.k >= 1024) {
        dispatch_1x32_sm120a<5, kScaleBlkK>(cfg.a_type, tma_a, tma_b, p, gx, stream);
    } else {
        dispatch_1x32_sm120a<4, kScaleBlkK>(cfg.a_type, tma_a, tma_b, p, gx, stream);
    }
}

template <int kScaleBlkK>
void launch_m_grouped_scale_impl(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    const std::int32_t* expert_offsets,
    int num_experts,
    const CUtensorMap& tma_a,
    const CUtensorMap& tma_b,
    int gx,
    cudaStream_t stream
) {
    ensure_sm120_fwd_attrs(stream);
    constexpr auto kSmem = static_cast<std::size_t>(detail::kSm120SmemBytes4s);
    const Sm120FwdParams p{
        v.sfa_ue8m0,
        v.sfb_ue8m0,
        nullptr,
        v.d_out,
        cfg.m,
        cfg.n,
        cfg.k,
        cfg.accumulate_f32,
        cfg.is_dx
    };
    if (cfg.a_type == V8Fp8ElemType::E5M2) {
        v8_mxfp8_m_grouped_gemm_1x32_sm120a_kernel<V8Fp8ElemType::E5M2, kScaleBlkK>
            <<<static_cast<unsigned int>(gx), 256U, kSmem, stream>>>(
                tma_a,
                tma_b,
                expert_offsets,
                num_experts,
                p
            );
    } else {
        v8_mxfp8_m_grouped_gemm_1x32_sm120a_kernel<V8Fp8ElemType::E4M3, kScaleBlkK>
            <<<static_cast<unsigned int>(gx), 256U, kSmem, stream>>>(
                tma_a,
                tma_b,
                expert_offsets,
                num_experts,
                p
            );
    }
}

}  // namespace

namespace detail {

void launch_v8_mxfp8_gemm_fwd_dx_sm120a(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    cudaStream_t stream
) {
    if (cfg.m <= 0 || cfg.n <= 0 || cfg.k <= 0) {
        return;
    }
    if (cfg.scale_mode == V8Fp8ScaleGranularity::Block1x128Parity) {
        launch_fwd_dx_sm120a_impl<128>(cfg, v, stream);
    } else {
        launch_fwd_dx_sm120a_impl<32>(cfg, v, stream);
    }
}

void launch_v8_mxfp8_m_grouped_gemm_sm120a(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    const std::int32_t* expert_offsets,
    int num_experts,
    cudaStream_t stream
) {
    if (cfg.m <= 0 || cfg.n <= 0 || cfg.k <= 0 || num_experts <= 0) {
        return;
    }
    CUtensorMap tma_a{};
    CUtensorMap tma_b{};
    if (!encode_tma_2d_u8_sm120a(
            tma_a,
            v.a_fp8,
            static_cast<std::uint64_t>(cfg.k),
            static_cast<std::uint64_t>(cfg.m),
            64U,
            128U,
            CU_TENSOR_MAP_SWIZZLE_64B
        ) ||
        !encode_tma_2d_u8_sm120a(
            tma_b,
            v.b_fp8,
            static_cast<std::uint64_t>(cfg.k),
            static_cast<std::uint64_t>(cfg.n) * static_cast<std::uint64_t>(num_experts),
            64U,
            128U,
            CU_TENSOR_MAP_SWIZZLE_64B
        )) {
        throw std::invalid_argument("v8 sm_120a M-grouped TMA descriptor encode failed");
    }
    const V8DeviceCaps caps = query_v8_device_caps();
    const int num_sms = (caps.sm_count > 0) ? caps.sm_count : 48;
    const int tiles = ((cfg.m + 127) / 128) * ((cfg.n + 127) / 128);
    const int gx = (tiles < num_sms) ? tiles : num_sms;

    if (cfg.scale_mode == V8Fp8ScaleGranularity::Block1x128Parity) {
        launch_m_grouped_scale_impl<
            128>(cfg, v, expert_offsets, num_experts, tma_a, tma_b, gx, stream);
    } else {
        launch_m_grouped_scale_impl<
            32>(cfg, v, expert_offsets, num_experts, tma_a, tma_b, gx, stream);
    }
}

}  // namespace detail

}  // namespace hydra3::kernels::v8
