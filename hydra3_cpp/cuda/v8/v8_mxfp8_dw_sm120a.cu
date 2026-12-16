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

struct Sm120DwParams {
    const std::uint8_t* sfa_col;
    const std::uint8_t* sfb_col;
    float* dst_f32;
    int m_out;
    int n_out;
    int k_red;
    int split_k;
    bool accumulate;
};

#if HYDRA3_V8_SM120A

struct Sm120DwRing {
    std::uint32_t sA_base0;
    std::uint32_t sB_base0;
    std::uint32_t mbar_base;
    int prod_slot;
    int cons_slot;
};

__device__ __forceinline__ Sm120DwRing
init_dw_ring_sm120a(std::uint8_t* smem_raw, const CUtensorMap* tma_a, const CUtensorMap* tma_b) {
    constexpr int kStages = 5;
    constexpr std::size_t kBytesA =
        static_cast<std::size_t>(kStages) * static_cast<std::size_t>(detail::kSm120StageBytesA128);
    constexpr std::size_t kBytesB =
        static_cast<std::size_t>(kStages) * static_cast<std::size_t>(detail::kSm120StageBytesB);
    Sm120DwRing ring{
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

__device__ __forceinline__ void inval_dw_ring_sm120a(const Sm120DwRing& ring) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (warp == 0 && detail::elect_one_sync_cta()) {
#pragma unroll
        for (int s = 0; s < 5; ++s) {
            detail::mbarrier_inval_cta(
                ring.mbar_base +
                static_cast<std::uint32_t>(s) * static_cast<std::uint32_t>(sizeof(std::uint64_t))
            );
        }
    }
}

template <int kScaleBlkK>
__device__ __forceinline__ std::uint32_t load_dw_sf_col_sm120a(
    const std::uint8_t* __restrict__ sf_col,
    int col_idx,
    int kt_abs,
    int col_stride
) {
    if (col_idx >= col_stride) {
        return detail::pack_ue8m0_1x128_broadcast(kV8Ue8m0One);
    }
    const auto cs = static_cast<std::size_t>(col_stride);
    const auto ci = static_cast<std::size_t>(col_idx);
    if constexpr (kScaleBlkK == 32) {
        const auto r0 = static_cast<std::size_t>(kt_abs * 2);
        return static_cast<std::uint32_t>(__ldg(sf_col + r0 * cs + ci)) |
            (static_cast<std::uint32_t>(__ldg(sf_col + (r0 + 1U) * cs + ci)) << 8U);
    } else {
        const auto r128 = static_cast<std::size_t>(kt_abs >> 1);
        return detail::pack_ue8m0_1x128_broadcast(__ldg(sf_col + r128 * cs + ci));
    }
}

template <V8Fp8ElemType kAType, int kKs, int kPairMod>
__device__ __forceinline__ void mma_dw_both_mi_sm120a(
    float (&acc)[2][8][4],
    int pair,
    const std::uint32_t (&a_reg)[2][4],
    const std::uint32_t (&b_reg)[4],
    std::uint32_t sfa_reg,
    std::uint32_t sfb_use
) {
    constexpr int kTB0 = kPairMod * 2;
    constexpr int kTB1 = kPairMod * 2 + 1;
    auto& c00 = acc[0][pair * 2 + 0];
    auto& c01 = acc[0][pair * 2 + 1];
    auto& c10 = acc[1][pair * 2 + 0];
    auto& c11 = acc[1][pair * 2 + 1];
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
        b_reg[2],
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
        b_reg[1],
        b_reg[3],
        sfa_reg,
        sfb_use
    );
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
        b_reg[2],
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
        b_reg[1],
        b_reg[3],
        sfa_reg,
        sfb_use
    );
}

// 5-stage 128x128x64 (84,608 B <= 99 KiB) zero-transpose dW engine using TMA SWIZZLE_128B
// and ldmatrix.m16n16.x2.trans.b8.
template <V8Fp8ElemType kAType, int kScaleBlkK, bool kDetWriteScratch>
__device__ __forceinline__ void run_dw_tile_sm120a(
    const CUtensorMap* tma_a,
    const CUtensorMap* tma_b,
    const Sm120DwParams& p,
    Sm120DwRing& ring,
    float* dst_f32,
    int m_coord,
    int n_coord,
    int kt_start,
    int kt_end,
    bool direct_store
) {
    constexpr int kStages = 5;
    constexpr int kPrefetch = kStages - 1;
    constexpr std::uint32_t kStageBytes = static_cast<std::uint32_t>(detail::kSm120StageBytesA128);
    constexpr std::uint32_t kTxBytes = 2U * kStageBytes;

    const int n_steps = kt_end - kt_start;
    if (n_steps <= 0 && !kDetWriteScratch && !direct_store) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m_ch = (warp >> 1) * 2;
    const int warp_n_ch = (warp & 1) * 4;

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

    if (n_steps > 0) {
        auto issue_ab = [&](int slot, int kt_abs) {
            const int s = slot % kStages;
            const std::uint32_t mbar_s = ring.mbar_base +
                static_cast<std::uint32_t>(s) * static_cast<std::uint32_t>(sizeof(std::uint64_t));
            const std::int32_t k_coord = static_cast<std::int32_t>(kt_abs * detail::kSm120TileK);
            detail::mbarrier_arrive_expect_tx_cta(mbar_s, kTxBytes);
            detail::tma_load_2d_cta(
                ring.sA_base0 + static_cast<std::uint32_t>(s) * kStageBytes,
                tma_a,
                static_cast<std::int32_t>(m_coord),
                k_coord,
                mbar_s
            );
            detail::tma_load_2d_cta(
                ring.sB_base0 + static_cast<std::uint32_t>(s) * kStageBytes,
                tma_b,
                static_cast<std::int32_t>(n_coord),
                k_coord,
                mbar_s
            );
        };

        if (warp == 0 && detail::elect_one_sync_cta()) {
#pragma unroll
            for (int pt = 0; pt < kPrefetch; ++pt) {
                if (pt < n_steps) {
                    issue_ab(ring.prod_slot + pt, kt_start + pt);
                }
            }
        }
        ring.prod_slot += (kPrefetch < n_steps) ? kPrefetch : n_steps;

        const int sfa_m_col = m_coord + warp_m_ch * 16 + detail::sfa_lane_m_row(lane);
        const int sfb_n_col0 = n_coord + warp_n_ch * 16 + detail::sfb_lane_n_col(lane);

        for (int step = 0; step < n_steps; ++step) {
            const int kt_abs = kt_start + step;
            if (step + kPrefetch < n_steps) {
                if (warp == 0 && detail::elect_one_sync_cta()) {
                    issue_ab(ring.prod_slot, kt_abs + kPrefetch);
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
                ring.sA_base0 + static_cast<std::uint32_t>(cur_s) * kStageBytes;
            const std::uint32_t cur_sB =
                ring.sB_base0 + static_cast<std::uint32_t>(cur_s) * kStageBytes;
            const std::uint32_t sfa_reg =
                load_dw_sf_col_sm120a<kScaleBlkK>(p.sfa_col, sfa_m_col, kt_abs, p.m_out);
            const std::uint32_t sfb0 =
                load_dw_sf_col_sm120a<kScaleBlkK>(p.sfb_col, sfb_n_col0, kt_abs, p.n_out);
            const std::uint32_t sfb1 =
                load_dw_sf_col_sm120a<kScaleBlkK>(p.sfb_col, sfb_n_col0 + 32, kt_abs, p.n_out);

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k_row = ks * 32 + lane;
                const int row_base = k_row * 128;
                const int row_swiz = detail::compute_swizzle_128b_chunk(k_row, 0);
                std::uint32_t a_reg[2][4];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int ch_sw = (warp_m_ch + mi) ^ row_swiz;
                    detail::ldmatrix_m16n16_x2_trans_b8_cta(
                        a_reg[mi][0],
                        a_reg[mi][1],
                        a_reg[mi][2],
                        a_reg[mi][3],
                        cur_sA + static_cast<std::uint32_t>(row_base + (ch_sw << 4))
                    );
                }
#pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const int ch_sw = (warp_n_ch + pair) ^ row_swiz;
                    std::uint32_t b_reg[4];
                    detail::ldmatrix_m16n16_x2_trans_b8_cta(
                        b_reg[0],
                        b_reg[1],
                        b_reg[2],
                        b_reg[3],
                        cur_sB + static_cast<std::uint32_t>(row_base + (ch_sw << 4))
                    );
                    const std::uint32_t sfb_use = (pair < 2) ? sfb0 : sfb1;
                    if (ks == 0) {
                        if ((pair & 1) == 0) {
                            mma_dw_both_mi_sm120a<kAType, 0, 0>(
                                acc,
                                pair,
                                a_reg,
                                b_reg,
                                sfa_reg,
                                sfb_use
                            );
                        } else {
                            mma_dw_both_mi_sm120a<kAType, 0, 1>(
                                acc,
                                pair,
                                a_reg,
                                b_reg,
                                sfa_reg,
                                sfb_use
                            );
                        }
                    } else if ((pair & 1) == 0) {
                        mma_dw_both_mi_sm120a<kAType, 1, 0>(
                            acc,
                            pair,
                            a_reg,
                            b_reg,
                            sfa_reg,
                            sfb_use
                        );
                    } else {
                        mma_dw_both_mi_sm120a<kAType, 1, 1>(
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
    }

    const int g_row = lane >> 2;
    const int g_col = (lane & 3) * 2;
    const int m_base = m_coord + warp_m_ch * 16 + g_row;
    const int n_base = n_coord + warp_n_ch * 16 + g_col;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_base + mi * 16;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c = n_base + ni * 8;
            if (c >= p.n_out) {
                continue;
            }
            if (r0 < p.m_out) {
                float* p0 = dst_f32 +
                    static_cast<std::size_t>(r0) * static_cast<std::size_t>(p.n_out) +
                    static_cast<std::size_t>(c);
                if (kDetWriteScratch || direct_store) {
                    *reinterpret_cast<float2*>(p0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                } else {
                    detail::red_global_add_v2_f32_dev(p0, acc[mi][ni][0], acc[mi][ni][1]);
                }
            }
            if (r1 < p.m_out) {
                float* p1 = dst_f32 +
                    static_cast<std::size_t>(r1) * static_cast<std::size_t>(p.n_out) +
                    static_cast<std::size_t>(c);
                if (kDetWriteScratch || direct_store) {
                    *reinterpret_cast<float2*>(p1) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                } else {
                    detail::red_global_add_v2_f32_dev(p1, acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
    }
}

#endif  // HYDRA3_V8_SM120A

__global__ __launch_bounds__(256, 6) void v8_mxfp8_dw_det_reduce_sm120a_kernel(
    const float* __restrict__ partials,
    float* __restrict__ dst_f32,
    std::size_t num_elems,
    int split_k,
    bool accumulate
) {
    const std::size_t elem_off =
        (static_cast<std::size_t>(blockIdx.x) * 256U + static_cast<std::size_t>(threadIdx.x)) * 4U;
    if (elem_off + 3U >= num_elems) {
        for (std::size_t i = elem_off; i < num_elems; ++i) {
            float sum = accumulate ? dst_f32[i] : 0.0f;
            for (int s = 0; s < split_k; ++s) {
                sum += partials[static_cast<std::size_t>(s) * num_elems + i];
            }
            dst_f32[i] = sum;
        }
        return;
    }
    float4 sum = accumulate ? *reinterpret_cast<const float4*>(dst_f32 + elem_off)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < split_k; ++s) {
        const float4 p = *reinterpret_cast<const float4*>(
            partials + static_cast<std::size_t>(s) * num_elems + elem_off
        );
        sum.x += p.x;
        sum.y += p.y;
        sum.z += p.z;
        sum.w += p.w;
    }
    *reinterpret_cast<float4*>(dst_f32 + elem_off) = sum;
}

template <V8Fp8ElemType kAType, int kScaleBlkK, bool kDetWriteScratch>
__global__ __launch_bounds__(256, 1) void v8_mxfp8_gemm_dw_splitk_sm120a_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    Sm120DwParams p
) {
#if HYDRA3_V8_SM120A
    detail::pdl_wait_dev();
    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    Sm120DwRing ring = init_dw_ring_sm120a(smem_raw, &tma_a, &tma_b);

    const int m_tiles = (p.m_out + 127) / 128;
    const int n_tiles = (p.n_out + 127) / 128;
    const int mn_tiles = m_tiles * n_tiles;
    const int total_jobs = mn_tiles * p.split_k;
    const std::size_t mat_elems =
        static_cast<std::size_t>(p.m_out) * static_cast<std::size_t>(p.n_out);
    const bool direct_store = (p.split_k == 1) && (!p.accumulate);

    for (int job = static_cast<int>(blockIdx.x); job < total_jobs;
         job += static_cast<int>(gridDim.x)) {
        const int sk = job / mn_tiles;
        const int mn_id = job - sk * mn_tiles;
        int mt = 0;
        int nt = 0;
        detail::compute_persistent_swizzled_tile(mn_id, m_tiles, n_tiles, 4, mt, nt);
        int kt_start = 0;
        int kt_end = 0;
        detail::compute_splitk_bk64_range(p.k_red, p.split_k, sk, kt_start, kt_end);
        float* tile_dst =
            kDetWriteScratch ? (p.dst_f32 + static_cast<std::size_t>(sk) * mat_elems) : p.dst_f32;
        run_dw_tile_sm120a<kAType, kScaleBlkK, kDetWriteScratch>(
            &tma_a,
            &tma_b,
            p,
            ring,
            tile_dst,
            mt * 128,
            nt * 128,
            kt_start,
            kt_end,
            direct_store
        );
    }
    inval_dw_ring_sm120a(ring);
    detail::pdl_launch_dependents_dev();
#else
    (void)tma_a;
    (void)tma_b;
    (void)p;
    __trap();
#endif
}

template <V8Fp8ElemType kAType, int kScaleBlkK, bool kDetWriteScratch>
__global__ __launch_bounds__(256, 1) void v8_mxfp8_k_grouped_gemm_dw_sm120a_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const std::int32_t* __restrict__ expert_offsets,
    int num_experts,
    Sm120DwParams p
) {
#if HYDRA3_V8_SM120A
    detail::pdl_wait_dev();
    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    Sm120DwRing ring = init_dw_ring_sm120a(smem_raw, &tma_a, &tma_b);

    const int m_tiles = (p.m_out + 127) / 128;
    const int n_tiles = (p.n_out + 127) / 128;
    const int mn_tiles = m_tiles * n_tiles;
    const int per_expert_jobs = mn_tiles * p.split_k;
    const int total_jobs = num_experts * per_expert_jobs;
    const std::size_t mat_elems =
        static_cast<std::size_t>(p.m_out) * static_cast<std::size_t>(p.n_out);
    const std::size_t all_elems = mat_elems * static_cast<std::size_t>(num_experts);
    const bool direct_store = (p.split_k == 1) && (!p.accumulate);

    for (int job = static_cast<int>(blockIdx.x); job < total_jobs;
         job += static_cast<int>(gridDim.x)) {
        const int eid = job / per_expert_jobs;
        const int rem = job - eid * per_expert_jobs;
        const int sk = rem / mn_tiles;
        const int mn_id = rem - sk * mn_tiles;
        int mt = 0;
        int nt = 0;
        detail::compute_persistent_swizzled_tile(mn_id, m_tiles, n_tiles, 4, mt, nt);
        const int row_begin = static_cast<int>(expert_offsets[eid]);
        const int expert_k = static_cast<int>(expert_offsets[eid + 1]) - row_begin;
        int rel_s = 0;
        int rel_e = 0;
        if (expert_k > 0) {
            detail::compute_splitk_bk64_range(expert_k, p.split_k, sk, rel_s, rel_e);
        }
        const int base_kt = row_begin / detail::kSm120TileK;
        float* tile_dst = kDetWriteScratch
            ? (p.dst_f32 + static_cast<std::size_t>(sk) * all_elems +
               static_cast<std::size_t>(eid) * mat_elems)
            : (p.dst_f32 + static_cast<std::size_t>(eid) * mat_elems);
        run_dw_tile_sm120a<kAType, kScaleBlkK, kDetWriteScratch>(
            &tma_a,
            &tma_b,
            p,
            ring,
            tile_dst,
            mt * 128,
            nt * 128,
            base_kt + rel_s,
            base_kt + rel_e,
            direct_store
        );
    }
    inval_dw_ring_sm120a(ring);
    detail::pdl_launch_dependents_dev();
#else
    (void)tma_a;
    (void)tma_b;
    (void)expert_offsets;
    (void)num_experts;
    (void)p;
    __trap();
#endif
}

template <typename Fn>
void set_dw_optin_smem(Fn fn, int smem_bytes) noexcept {
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
}

template <V8Fp8ElemType kAType, int kScaleBlkK>
void register_dw_pair_sm120a() noexcept {
    constexpr int kSmem = detail::kSm120SmemBytes5s;
    set_dw_optin_smem(v8_mxfp8_gemm_dw_splitk_sm120a_kernel<kAType, kScaleBlkK, false>, kSmem);
    set_dw_optin_smem(v8_mxfp8_gemm_dw_splitk_sm120a_kernel<kAType, kScaleBlkK, true>, kSmem);
    set_dw_optin_smem(v8_mxfp8_k_grouped_gemm_dw_sm120a_kernel<kAType, kScaleBlkK, false>, kSmem);
    set_dw_optin_smem(v8_mxfp8_k_grouped_gemm_dw_sm120a_kernel<kAType, kScaleBlkK, true>, kSmem);
}

void ensure_sm120_dw_attrs(cudaStream_t stream) noexcept {
    static std::once_flag once;
    std::call_once(once, [stream]() {
        const bool capturing = detail::sm120a_stream_is_capturing(stream);
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        const bool swapped =
            capturing && (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
        register_dw_pair_sm120a<V8Fp8ElemType::E4M3, 32>();
        register_dw_pair_sm120a<V8Fp8ElemType::E5M2, 32>();
        register_dw_pair_sm120a<V8Fp8ElemType::E4M3, 128>();
        register_dw_pair_sm120a<V8Fp8ElemType::E5M2, 128>();
        if (swapped) {
            (void)cudaThreadExchangeStreamCaptureMode(&mode);
        }
    });
}

int choose_dw_split_k(int m_out, int n_out, int k_red, int req_sk, int num_sms) noexcept {
    const int total_bk = (k_red + detail::kSm120TileK - 1) / detail::kSm120TileK;
    if (total_bk <= 1) {
        return 1;
    }
    int sk = req_sk;
    if (sk <= 0) {
        const int mn = ((m_out + 127) / 128) * ((n_out + 127) / 128);
        sk = (mn > 0) ? ((num_sms + mn - 1) / mn) : 1;
        if (sk > 8) {
            sk = 8;
        }
    }
    if (sk < 1) {
        sk = 1;
    }
    return (sk > total_bk) ? total_bk : sk;
}

template <V8Fp8ElemType kAType, int kScaleBlkK>
void launch_dw_impl(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    const CUtensorMap& tma_a,
    const CUtensorMap& tma_b,
    int split_k,
    int gx,
    cudaStream_t stream
) {
    ensure_sm120_dw_attrs(stream);
    constexpr auto kSmem = static_cast<std::size_t>(detail::kSm120SmemBytes5s);
    const bool det_scratch =
        cfg.deterministic_reduce && (split_k > 1) && (v.splitk_scratch_f32 != nullptr);
    auto* d_out = static_cast<float*>(v.d_out);
    const std::size_t n_el = static_cast<std::size_t>(cfg.m) * static_cast<std::size_t>(cfg.n);
    const Sm120DwParams p{
        v.sfa_ue8m0,
        v.sfb_ue8m0,
        det_scratch ? v.splitk_scratch_f32 : d_out,
        cfg.m,
        cfg.n,
        cfg.k,
        split_k,
        cfg.accumulate_f32
    };
    if (det_scratch) {
        v8_mxfp8_gemm_dw_splitk_sm120a_kernel<kAType, kScaleBlkK, true>
            <<<static_cast<unsigned int>(gx), 256U, kSmem, stream>>>(tma_a, tma_b, p);
        const dim3 rg(static_cast<unsigned int>((((n_el + 3U) / 4U) + 255U) / 256U));
        v8_mxfp8_dw_det_reduce_sm120a_kernel<<<rg, 256U, 0, stream>>>(
            v.splitk_scratch_f32,
            d_out,
            n_el,
            split_k,
            cfg.accumulate_f32
        );
    } else {
        if (split_k > 1 && !cfg.accumulate_f32) {
            (void)cudaMemsetAsync(d_out, 0, n_el * sizeof(float), stream);
        }
        v8_mxfp8_gemm_dw_splitk_sm120a_kernel<kAType, kScaleBlkK, false>
            <<<static_cast<unsigned int>(gx), 256U, kSmem, stream>>>(tma_a, tma_b, p);
    }
}

template <V8Fp8ElemType kAType, int kScaleBlkK>
void launch_k_grouped_impl(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    const std::int32_t* expert_offsets,
    int num_experts,
    const CUtensorMap& tma_a,
    const CUtensorMap& tma_b,
    int split_k,
    int gx,
    cudaStream_t stream
) {
    ensure_sm120_dw_attrs(stream);
    constexpr auto kSmem = static_cast<std::size_t>(detail::kSm120SmemBytes5s);
    const bool det_scratch =
        cfg.deterministic_reduce && (split_k > 1) && (v.splitk_scratch_f32 != nullptr);
    auto* d_out = static_cast<float*>(v.d_out);
    const std::size_t n_el = static_cast<std::size_t>(num_experts) *
        static_cast<std::size_t>(cfg.m) * static_cast<std::size_t>(cfg.n);
    const Sm120DwParams p{
        v.sfa_ue8m0,
        v.sfb_ue8m0,
        det_scratch ? v.splitk_scratch_f32 : d_out,
        cfg.m,
        cfg.n,
        cfg.k,
        split_k,
        cfg.accumulate_f32
    };
    if (det_scratch) {
        v8_mxfp8_k_grouped_gemm_dw_sm120a_kernel<kAType, kScaleBlkK, true>
            <<<static_cast<unsigned int>(gx), 256U, kSmem, stream>>>(
                tma_a,
                tma_b,
                expert_offsets,
                num_experts,
                p
            );
        const dim3 rg(static_cast<unsigned int>((((n_el + 3U) / 4U) + 255U) / 256U));
        v8_mxfp8_dw_det_reduce_sm120a_kernel<<<rg, 256U, 0, stream>>>(
            v.splitk_scratch_f32,
            d_out,
            n_el,
            split_k,
            cfg.accumulate_f32
        );
    } else {
        if (split_k > 1 && !cfg.accumulate_f32) {
            (void)cudaMemsetAsync(d_out, 0, n_el * sizeof(float), stream);
        }
        v8_mxfp8_k_grouped_gemm_dw_sm120a_kernel<kAType, kScaleBlkK, false>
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

void launch_v8_mxfp8_gemm_dw_sm120a(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    cudaStream_t stream
) {
    if (cfg.m <= 0 || cfg.n <= 0 || cfg.k <= 0) {
        return;
    }
    const int k_pad = ceil_align_int(
        cfg.k,
        (cfg.scale_mode == V8Fp8ScaleGranularity::Block1x128Parity) ? 128 : kSm120TileK
    );
    CUtensorMap tma_a{};
    CUtensorMap tma_b{};
    if (!encode_tma_2d_u8_sm120a(
            tma_a,
            v.a_fp8,
            static_cast<std::uint64_t>(cfg.m),
            static_cast<std::uint64_t>(k_pad),
            128U,
            static_cast<std::uint32_t>(kSm120TileK),
            CU_TENSOR_MAP_SWIZZLE_128B
        ) ||
        !encode_tma_2d_u8_sm120a(
            tma_b,
            v.b_fp8,
            static_cast<std::uint64_t>(cfg.n),
            static_cast<std::uint64_t>(k_pad),
            128U,
            static_cast<std::uint32_t>(kSm120TileK),
            CU_TENSOR_MAP_SWIZZLE_128B
        )) {
        throw std::invalid_argument("v8 sm_120a MXFP8 dW TMA descriptor encode failed");
    }
    const V8DeviceCaps caps = query_v8_device_caps();
    const int num_sms = (caps.sm_count > 0) ? caps.sm_count : 48;
    const int sk = choose_dw_split_k(cfg.m, cfg.n, k_pad, cfg.split_k, num_sms);
    const int jobs = ((cfg.m + 127) / 128) * ((cfg.n + 127) / 128) * sk;
    const int gx = (jobs < num_sms) ? jobs : num_sms;

    if (cfg.scale_mode == V8Fp8ScaleGranularity::Block1x128Parity) {
        if (cfg.a_type == V8Fp8ElemType::E5M2) {
            launch_dw_impl<V8Fp8ElemType::E5M2, 128>(cfg, v, tma_a, tma_b, sk, gx, stream);
        } else {
            launch_dw_impl<V8Fp8ElemType::E4M3, 128>(cfg, v, tma_a, tma_b, sk, gx, stream);
        }
    } else if (cfg.a_type == V8Fp8ElemType::E5M2) {
        launch_dw_impl<V8Fp8ElemType::E5M2, 32>(cfg, v, tma_a, tma_b, sk, gx, stream);
    } else {
        launch_dw_impl<V8Fp8ElemType::E4M3, 32>(cfg, v, tma_a, tma_b, sk, gx, stream);
    }
}

void launch_v8_mxfp8_k_grouped_gemm_dw_sm120a(
    const Fp8GemmConfig& cfg,
    const Fp8GemmViews& v,
    const std::int32_t* expert_offsets,
    int num_experts,
    cudaStream_t stream
) {
    if (cfg.m <= 0 || cfg.n <= 0 || cfg.k <= 0 || num_experts <= 0) {
        return;
    }
    const int k_pad = ceil_align_int(cfg.k, 128);
    CUtensorMap tma_a{};
    CUtensorMap tma_b{};
    if (!encode_tma_2d_u8_sm120a(
            tma_a,
            v.a_fp8,
            static_cast<std::uint64_t>(cfg.m),
            static_cast<std::uint64_t>(k_pad),
            128U,
            static_cast<std::uint32_t>(kSm120TileK),
            CU_TENSOR_MAP_SWIZZLE_128B
        ) ||
        !encode_tma_2d_u8_sm120a(
            tma_b,
            v.b_fp8,
            static_cast<std::uint64_t>(cfg.n),
            static_cast<std::uint64_t>(k_pad),
            128U,
            static_cast<std::uint32_t>(kSm120TileK),
            CU_TENSOR_MAP_SWIZZLE_128B
        )) {
        throw std::invalid_argument("v8 sm_120a K-grouped dW TMA descriptor encode failed");
    }
    const V8DeviceCaps caps = query_v8_device_caps();
    const int num_sms = (caps.sm_count > 0) ? caps.sm_count : 48;
    const int sk = (cfg.split_k > 0) ? cfg.split_k : 1;
    const int jobs = num_experts * ((cfg.m + 127) / 128) * ((cfg.n + 127) / 128) * sk;
    const int gx = (jobs < num_sms) ? jobs : num_sms;

    if (cfg.scale_mode == V8Fp8ScaleGranularity::Block1x128Parity) {
        if (cfg.a_type == V8Fp8ElemType::E5M2) {
            launch_k_grouped_impl<V8Fp8ElemType::E5M2, 128>(
                cfg,
                v,
                expert_offsets,
                num_experts,
                tma_a,
                tma_b,
                sk,
                gx,
                stream
            );
        } else {
            launch_k_grouped_impl<V8Fp8ElemType::E4M3, 128>(
                cfg,
                v,
                expert_offsets,
                num_experts,
                tma_a,
                tma_b,
                sk,
                gx,
                stream
            );
        }
    } else if (cfg.a_type == V8Fp8ElemType::E5M2) {
        launch_k_grouped_impl<V8Fp8ElemType::E5M2, 32>(
            cfg,
            v,
            expert_offsets,
            num_experts,
            tma_a,
            tma_b,
            sk,
            gx,
            stream
        );
    } else {
        launch_k_grouped_impl<V8Fp8ElemType::E4M3, 32>(
            cfg,
            v,
            expert_offsets,
            num_experts,
            tma_a,
            tma_b,
            sk,
            gx,
            stream
        );
    }
}

}  // namespace detail

}  // namespace hydra3::kernels::v8
