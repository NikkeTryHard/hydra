#include <cuda.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

#include "detail/mxfp8_common.cuh"
#include "hydra3/kernels/g4/mxfp8_dw_g4.cuh"

namespace hydra3::kernels {

namespace {

inline constexpr int kTmaDwG4BM = 128;
inline constexpr int kTmaDwG4BN = 128;
inline constexpr int kTmaDwG4BK = 128;
inline constexpr int kTmaDwG4Stages = 3;
inline constexpr int kTmaDwG4StageBytes = kTmaDwG4BK * kTmaDwG4BM;
inline constexpr int kTmaDwG4DynSmemBytes = 2 * kTmaDwG4Stages * kTmaDwG4StageBytes + 128;
inline constexpr int kTmaDwG4MaxWaves = 1;

struct Mxfp8DwG4Args {
    const float* d_scale_a;
    const float* d_scale_b;
    float* C_f32;
    int K;
    int N;
};

#if HYDRA3_SM120A_MXFP8

__device__ __forceinline__ bool elect_one_dw_g4() {
    std::uint32_t elected = 0U;
    asm volatile("{ .reg .pred p_out; elect.sync _|p_out, 0xFFFFFFFF; selp.b32 %0, 1, 0, p_out; }\n"
                 : "=r"(elected));
    return elected != 0U;
}

__device__ __forceinline__ void mbar_init_dw_g4(std::uint32_t mbar_smem) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" : : "r"(mbar_smem) : "memory");
}

__device__ __forceinline__ void mbar_inval_dw_g4(std::uint32_t mbar_smem) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" : : "r"(mbar_smem) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx_dw_g4(
    std::uint32_t mbar_smem,
    std::uint32_t tx_bytes
) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                 :
                 : "r"(mbar_smem), "r"(tx_bytes)
                 : "memory");
}

__device__ __forceinline__ void mbar_wait_dw_g4(std::uint32_t mbar_smem, std::uint32_t phase) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "WAIT_DW_G4_%=:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n\t"
        "@!p bra WAIT_DW_G4_%=;\n\t"
        "}\n"
        :
        : "r"(mbar_smem), "r"(phase)
        : "memory"
    );
}

__device__ __forceinline__ void tma_load_2d_dw_g4(
    std::uint32_t smem_dst,
    const CUtensorMap* tensor_map,
    std::int32_t coord0,
    std::int32_t coord1,
    std::uint32_t mbar_smem
) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :
        : "r"(smem_dst), "l"(tensor_map), "r"(coord0), "r"(coord1), "r"(mbar_smem)
        : "memory"
    );
}

#endif  // HYDRA3_SM120A_MXFP8

// Native Blackwell sm_120a 2D TMA 3-stage Split-K weight gradient kernel for G4:
//   C[out_dim, in_dim] = alpha * A^T @ B (+ existing C when !kOverwrite).
// Reads row-major dy_e5m2[rows, out_dim] and x_e4m3[rows, in_dim] with zero
// prior transpose and zero register spilling (STACK: 0, 1 CTA/SM).
template <bool kOverwrite>
__global__ __launch_bounds__(256, 1) void mxfp8_dw_tma_splitk_g4_kernel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    Mxfp8DwG4Args p
) {
#if HYDRA3_SM120A_MXFP8
    using detail::ldmatrix_m16n16_x2_trans_b8;
    using detail::mma_mxfp8_e5m2_e4m3;
    using detail::red_global_add_v2_f32;

    constexpr int kBM = kTmaDwG4BM;
    constexpr int kBN = kTmaDwG4BN;
    constexpr int kBK = kTmaDwG4BK;
    constexpr int kStages = kTmaDwG4Stages;
    constexpr int kPrefetch = kStages - 1;
    constexpr std::uint32_t kStageBytes = static_cast<std::uint32_t>(kTmaDwG4StageBytes);
    constexpr std::uint32_t kTxBytes = 2U * kStageBytes;

    const int n_tiles = p.N / kBN;
    const int mn_id = static_cast<int>(blockIdx.x);
    const int m_tile = mn_id / n_tiles;
    const int n_tile = mn_id - m_tile * n_tiles;

    const int sk = static_cast<int>(blockIdx.y);
    const int split_k = static_cast<int>(gridDim.y);
    const int k_tiles = (p.K + kBK - 1) / kBK;
    const int kt_start = (k_tiles * sk) / split_k;
    const int kt_end = (k_tiles * (sk + 1)) / split_k;
    const int n_steps = kt_end - kt_start;
    if (n_steps <= 0) {
        return;
    }

    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    std::uint8_t* sA0 = smem_raw;
    std::uint8_t* sB0 = sA0 + static_cast<std::size_t>(kStages) * kStageBytes;
    auto* mbar =
        reinterpret_cast<std::uint64_t*>(sB0 + static_cast<std::size_t>(kStages) * kStageBytes);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const auto sA_base0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(sA0));
    const auto sB_base0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(sB0));
    const auto mbar_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(mbar));

    if (warp == 0 && elect_one_dw_g4()) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
            mbar_init_dw_g4(mbar_base + static_cast<std::uint32_t>(s) * 8U);
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("prefetch.tensormap [%0];\n" : : "l"(&tma_a) : "memory");
        asm volatile("prefetch.tensormap [%0];\n" : : "l"(&tma_b) : "memory");
    }
    __syncthreads();

    const std::int32_t m_coord = static_cast<std::int32_t>(m_tile * kBM);
    const std::int32_t n_coord = static_cast<std::int32_t>(n_tile * kBN);

    auto issue_tma_ab = [&](int stage, int kt) {
        const std::uint32_t stage_off = static_cast<std::uint32_t>(stage) * kStageBytes;
        const std::uint32_t mbar_s = mbar_base + static_cast<std::uint32_t>(stage) * 8U;
        const std::int32_t k_coord = static_cast<std::int32_t>(kt * kBK);
        mbar_expect_tx_dw_g4(mbar_s, kTxBytes);
        tma_load_2d_dw_g4(sA_base0 + stage_off, &tma_a, m_coord, k_coord, mbar_s);
        tma_load_2d_dw_g4(sB_base0 + stage_off, &tma_b, n_coord, k_coord, mbar_s);
    };

    if (warp == 0 && elect_one_dw_g4()) {
#pragma unroll
        for (int pf = 0; pf < kPrefetch; ++pf) {
            if (pf < n_steps) {
                issue_tma_ab(pf, kt_start + pf);
            }
        }
    }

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

    int cur_s = 0;
    int pre_s = kStages - 1;
    std::uint32_t cur_phase = 0U;

    for (int step = 0; step < n_steps; ++step) {
        if (step + kPrefetch < n_steps && warp == 0 && elect_one_dw_g4()) {
            issue_tma_ab(pre_s, kt_start + step + kPrefetch);
        }

        const std::uint32_t cur_mbar = mbar_base + static_cast<std::uint32_t>(cur_s) * 8U;
        mbar_wait_dw_g4(cur_mbar, cur_phase);

        const std::uint32_t stage_off = static_cast<std::uint32_t>(cur_s) * kStageBytes;
        const std::uint32_t cur_sA = sA_base0 + stage_off;
        const std::uint32_t cur_sB = sB_base0 + stage_off;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_row = ks * 32 + lane;
            const int row_base = k_row * kBM;
            const int row_swiz = k_row & 7;

            std::uint32_t a_reg[2][4];
            std::uint32_t b_reg[4][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ch_swiz = (warp_m_ch + mi) ^ row_swiz;
                ldmatrix_m16n16_x2_trans_b8(
                    a_reg[mi][0],
                    a_reg[mi][1],
                    a_reg[mi][2],
                    a_reg[mi][3],
                    cur_sA + static_cast<std::uint32_t>(row_base + (ch_swiz << 4))
                );
            }
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int ch_swiz = (warp_n_ch + pair) ^ row_swiz;
                ldmatrix_m16n16_x2_trans_b8(
                    b_reg[pair][0],
                    b_reg[pair][1],
                    b_reg[pair][2],
                    b_reg[pair][3],
                    cur_sB + static_cast<std::uint32_t>(row_base + (ch_swiz << 4))
                );
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    mma_mxfp8_e5m2_e4m3(
                        acc[mi][pair * 2 + 0][0],
                        acc[mi][pair * 2 + 0][1],
                        acc[mi][pair * 2 + 0][2],
                        acc[mi][pair * 2 + 0][3],
                        a_reg[mi][0],
                        a_reg[mi][1],
                        a_reg[mi][2],
                        a_reg[mi][3],
                        b_reg[pair][0],
                        b_reg[pair][2]
                    );
                    mma_mxfp8_e5m2_e4m3(
                        acc[mi][pair * 2 + 1][0],
                        acc[mi][pair * 2 + 1][1],
                        acc[mi][pair * 2 + 1][2],
                        acc[mi][pair * 2 + 1][3],
                        a_reg[mi][0],
                        a_reg[mi][1],
                        a_reg[mi][2],
                        a_reg[mi][3],
                        b_reg[pair][1],
                        b_reg[pair][3]
                    );
                }
            }
        }
        __syncthreads();
        pre_s = cur_s;
        ++cur_s;
        if (cur_s == kStages) {
            cur_s = 0;
            cur_phase ^= 1U;
        }
    }

    if (warp == 0 && elect_one_dw_g4()) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
            mbar_inval_dw_g4(mbar_base + static_cast<std::uint32_t>(s) * 8U);
        }
    }

    const float alpha = (*p.d_scale_a) * (*p.d_scale_b);
    const int g_row = lane >> 2;
    const int g_col = (lane & 3) * 2;
    const int m_base = m_tile * kBM + warp_m_ch * 16 + g_row;
    const int n_base = n_tile * kBN + warp_n_ch * 16 + g_col;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_base + mi * 16;
        const int r1 = r0 + 8;
        float* row0 =
            p.C_f32 + static_cast<std::size_t>(r0) * static_cast<std::size_t>(p.N) + n_base;
        float* row1 =
            p.C_f32 + static_cast<std::size_t>(r1) * static_cast<std::size_t>(p.N) + n_base;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c = ni * 8;
            const float v00 = acc[mi][ni][0] * alpha;
            const float v01 = acc[mi][ni][1] * alpha;
            const float v10 = acc[mi][ni][2] * alpha;
            const float v11 = acc[mi][ni][3] * alpha;
            if constexpr (kOverwrite) {
                *reinterpret_cast<float2*>(row0 + c) = make_float2(v00, v01);
                *reinterpret_cast<float2*>(row1 + c) = make_float2(v10, v11);
            } else {
                red_global_add_v2_f32(row0 + c, v00, v01);
                red_global_add_v2_f32(row1 + c, v10, v11);
            }
        }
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

bool encode_tma_2d_dw_g4(
    CUtensorMap& map,
    const void* gmem_ptr,
    int dim_inner,
    int dim_outer
) noexcept {
    if (gmem_ptr == nullptr || (reinterpret_cast<std::uintptr_t>(gmem_ptr) & 15U) != 0U ||
        dim_inner <= 0 || dim_outer <= 0 || (dim_inner & 15) != 0) {
        return false;
    }
    const cuuint64_t global_dims[2] = {
        static_cast<std::uint64_t>(dim_inner),
        static_cast<std::uint64_t>(dim_outer),
    };
    const cuuint64_t global_strides[1] = {static_cast<std::uint64_t>(dim_inner)};
    const cuuint32_t box_dims[2] = {
        static_cast<cuuint32_t>(kTmaDwG4BM),
        static_cast<cuuint32_t>(kTmaDwG4BK),
    };
    const cuuint32_t elem_strides[2] = {1U, 1U};
    return cuTensorMapEncodeTiled(
               &map,
               CU_TENSOR_MAP_DATA_TYPE_UINT8,
               2U,
               const_cast<void*>(gmem_ptr),
               global_dims,
               global_strides,
               box_dims,
               elem_strides,
               CU_TENSOR_MAP_INTERLEAVE_NONE,
               CU_TENSOR_MAP_SWIZZLE_128B,
               CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
           ) == CUDA_SUCCESS;
}

void ensure_mxfp8_dw_g4_attrs(cudaStream_t stream) noexcept {
    static std::once_flag once;
    std::call_once(once, [stream]() {
        // Temporarily relax thread capture mode if first launch occurs inside a
        // captured CUDA Graph so dynamic SMEM and carveout attributes still land.
        const bool capturing = detail::stream_is_capturing(stream);
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        const bool swapped =
            capturing && (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
        (void)cuInit(0U);
        detail::set_dyn_smem_and_carveout(
            reinterpret_cast<const void*>(mxfp8_dw_tma_splitk_g4_kernel<false>),
            kTmaDwG4DynSmemBytes
        );
        detail::set_dyn_smem_and_carveout(
            reinterpret_cast<const void*>(mxfp8_dw_tma_splitk_g4_kernel<true>),
            kTmaDwG4DynSmemBytes
        );
        if (swapped) {
            (void)cudaThreadExchangeStreamCaptureMode(&mode);
        }
    });
}

int choose_dw_g4_split_k(int mn_tiles, int k_tiles, int sm_count, int max_waves) noexcept {
    const int target_ctas = sm_count * max_waves;
    int split_k = target_ctas / mn_tiles;
    if (split_k < 1) {
        split_k = 1;
    }
    if (split_k > k_tiles) {
        split_k = k_tiles;
    }
    return split_k;
}

}  // namespace

bool mxfp8_dw_g4_available() noexcept {
    static int cached = -1;
    if (cached >= 0) {
        return cached != 0;
    }
    int dev = 0;
    int major = 0;
    int minor = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
        cached = (major == 12 && minor == 0) ? 1 : 0;
        return cached != 0;
    }
    return false;
}

bool mxfp8_dw_g4_supported(
    int rows,
    int out_dim,
    int in_dim,
    const void* dy_e5m2,
    const void* x_e4m3,
    const void* dw_f32
) noexcept {
    if (!mxfp8_dw_g4_available() || rows <= 0 || out_dim < kTmaDwG4BM || in_dim < kTmaDwG4BN ||
        (out_dim % kTmaDwG4BM) != 0 || (in_dim % kTmaDwG4BN) != 0 || dy_e5m2 == nullptr ||
        x_e4m3 == nullptr || dw_f32 == nullptr) {
        return false;
    }
    return ((reinterpret_cast<std::uintptr_t>(dy_e5m2) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(x_e4m3) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(dw_f32) & 7U) == 0U);
}

void prepare_mxfp8_dw_g4_kernels() noexcept {
    if (mxfp8_dw_g4_available()) {
        (void)detail::query_sm_count();
        ensure_mxfp8_dw_g4_attrs(nullptr);
    }
}

void launch_mxfp8_dw_fp32_g4(const Mxfp8DwG4Params& p, cudaStream_t stream) {
    if (p.rows <= 0) {
        return;
    }
    const char* const op = "launch_mxfp8_dw_fp32_g4";
    if (!mxfp8_dw_g4_supported(p.rows, p.out_dim, p.in_dim, p.dy_e5m2, p.x_e4m3, p.dw_f32)) {
        throw std::invalid_argument(std::string(op) + ": unsupported shape or alignment");
    }
    if (p.d_scale_dy == nullptr || p.d_scale_x == nullptr) {
        throw std::invalid_argument(std::string(op) + ": null scale pointer");
    }
    ensure_mxfp8_dw_g4_attrs(stream);
    CUtensorMap tma_a{};
    CUtensorMap tma_b{};
    if (!encode_tma_2d_dw_g4(tma_a, p.dy_e5m2, p.out_dim, p.rows) ||
        !encode_tma_2d_dw_g4(tma_b, p.x_e4m3, p.in_dim, p.rows)) {
        throw std::invalid_argument(std::string(op) + ": TMA descriptor encoding failed");
    }
    const int mn_tiles = (p.out_dim / kTmaDwG4BM) * (p.in_dim / kTmaDwG4BN);
    const int k_tiles = (p.rows + kTmaDwG4BK - 1) / kTmaDwG4BK;
    const int split_k =
        choose_dw_g4_split_k(mn_tiles, k_tiles, detail::query_sm_count(), kTmaDwG4MaxWaves);
    const dim3 grid(static_cast<unsigned int>(mn_tiles), static_cast<unsigned int>(split_k));
    const Mxfp8DwG4Args args{p.d_scale_dy, p.d_scale_x, p.dw_f32, p.rows, p.in_dim};
    const auto smem_bytes = static_cast<std::size_t>(kTmaDwG4DynSmemBytes);
    if (!p.accumulate && split_k == 1) {
        mxfp8_dw_tma_splitk_g4_kernel<true><<<grid, 256U, smem_bytes, stream>>>(tma_a, tma_b, args);
        return;
    }
    if (!p.accumulate) {
        (void)cudaMemsetAsync(
            p.dw_f32,
            0,
            static_cast<std::size_t>(p.out_dim) * static_cast<std::size_t>(p.in_dim) *
                sizeof(float),
            stream
        );
    }
    mxfp8_dw_tma_splitk_g4_kernel<false><<<grid, 256U, smem_bytes, stream>>>(tma_a, tma_b, args);
}

}  // namespace hydra3::kernels
