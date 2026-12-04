#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <mutex>

#include "detail/mxfp8_common.cuh"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

// Full-rate Blackwell sm_120a Split-K weight gradient kernel:
//   C[M, N] += alpha * A^T @ B
// where A is [K, M] row-major FP8 E5M2 and B is [K, N] row-major FP8 E4M3,
// with M and N divisible by 128. Uses BK=128, 3-stage cp.async (96 KiB dynamic
// SMEM, 1 CTA/SM), hardware ldmatrix.m16n16.x2.trans.b8, full-rate
// kind::mxf8f6f4 MMA, and vectorized red.global.v2.f32.add epilogue with no
// separate split-K reduction kernel.
__global__ __launch_bounds__(256, 1) void mxfp8_dw_splitk_kernel(
    const std::uint8_t* __restrict__ A_e5m2,
    const float* __restrict__ d_scale_a,
    const std::uint8_t* __restrict__ B_e4m3,
    const float* __restrict__ d_scale_b,
    float* __restrict__ C_f32,
    int K,
    int M,
    int N
) {
#if HYDRA3_SM120A_MXFP8
    using detail::cp_async_cg_16;
    using detail::ldmatrix_m16n16_x2_trans_b8;
    using detail::mma_mxfp8_e5m2_e4m3;
    using detail::red_global_add_v2_f32;

    constexpr int kBM = 128;
    constexpr int kBN = 128;
    constexpr int kBK = 128;
    constexpr std::uint32_t kStageBytes = static_cast<std::uint32_t>(kBK * kBM);

    extern __shared__ std::uint8_t smem_raw[];
    std::uint8_t* sA0 = smem_raw;
    std::uint8_t* sB0 = sA0 + 3U * kStageBytes;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_tiles = N / kBN;
    const int mn_id = static_cast<int>(blockIdx.x);
    const int m_tile = mn_id / n_tiles;
    const int n_tile = mn_id - m_tile * n_tiles;

    const int sk = static_cast<int>(blockIdx.y);
    const int split_k = static_cast<int>(gridDim.y);
    const int k_tiles = (K + kBK - 1) / kBK;
    const int kt_start = (k_tiles * sk) / split_k;
    const int kt_end = (k_tiles * (sk + 1)) / split_k;
    const int n_steps = kt_end - kt_start;
    if (n_steps <= 0) {
        return;
    }

    const auto sA_base0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(sA0));
    const auto sB_base0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(sB0));

    const int load_c = tid & 7;
    const int load_r0 = tid >> 3;
    const std::uint8_t* A_col = A_e5m2 + static_cast<std::size_t>(m_tile * kBM + (load_c << 4));
    const std::uint8_t* B_col = B_e4m3 + static_cast<std::size_t>(n_tile * kBN + (load_c << 4));

    auto issue_ab = [&](int stage, int kt) {
        const std::uint32_t stage_off = static_cast<std::uint32_t>(stage) * kStageBytes;
        const std::uint32_t ba = sA_base0 + stage_off;
        const std::uint32_t bb = sB_base0 + stage_off;
        const int kb = kt * kBK;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = load_r0 + s * 32;
            const int gk = kb + r;
            const int c_swiz = load_c ^ (r & 7);
            const std::uint32_t off = static_cast<std::uint32_t>(r * kBM + (c_swiz << 4));
            if (gk < K) {
                cp_async_cg_16(
                    ba + off,
                    A_col + static_cast<std::size_t>(gk) * static_cast<std::size_t>(M)
                );
                cp_async_cg_16(
                    bb + off,
                    B_col + static_cast<std::size_t>(gk) * static_cast<std::size_t>(N)
                );
            } else {
                *reinterpret_cast<uint4*>(sA0 + stage_off + off) = make_uint4(0U, 0U, 0U, 0U);
                *reinterpret_cast<uint4*>(sB0 + stage_off + off) = make_uint4(0U, 0U, 0U, 0U);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    issue_ab(0, kt_start);
    if (n_steps > 1) {
        issue_ab(1, kt_start + 1);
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
    int pre_s = 2;
    for (int step = 0; step < n_steps; ++step) {
        if (step + 2 < n_steps) {
            issue_ab(pre_s, kt_start + step + 2);
            asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        } else if (step + 1 < n_steps) {
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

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
        cur_s = (cur_s == 2) ? 0 : (cur_s + 1);
    }

    const float alpha = (*d_scale_a) * (*d_scale_b);
    const int g_row = lane >> 2;
    const int g_col = (lane & 3) * 2;
    const int m_base = m_tile * kBM + warp_m_ch * 16 + g_row;
    const int n_base = n_tile * kBN + warp_n_ch * 16 + g_col;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_base + mi * 16;
        const int r1 = r0 + 8;
        float* row0 = C_f32 + static_cast<std::size_t>(r0) * static_cast<std::size_t>(N) + n_base;
        float* row1 = C_f32 + static_cast<std::size_t>(r1) * static_cast<std::size_t>(N) + n_base;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c = ni * 8;
            red_global_add_v2_f32(row0 + c, acc[mi][ni][0] * alpha, acc[mi][ni][1] * alpha);
            red_global_add_v2_f32(row1 + c, acc[mi][ni][2] * alpha, acc[mi][ni][3] * alpha);
        }
    }
#else
    (void)A_e5m2;
    (void)d_scale_a;
    (void)B_e4m3;
    (void)d_scale_b;
    (void)C_f32;
    (void)K;
    (void)M;
    (void)N;
#endif
}

}  // namespace

namespace detail {

void ensure_mxfp8_dw_carveout(cudaStream_t stream) noexcept {
    static std::once_flag once;
    if (stream_is_capturing(stream)) {
        return;
    }
    std::call_once(once, []() {
        set_dyn_smem_and_carveout(
            reinterpret_cast<const void*>(mxfp8_dw_splitk_kernel),
            kDwDynSmemBytes
        );
    });
}

}  // namespace detail

bool mxfp8_fused_gemm_available() noexcept {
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

void prepare_mxfp8_gemm_kernels() noexcept {
    if (mxfp8_fused_gemm_available()) {
        (void)detail::query_sm_count();
        detail::ensure_mxfp8_k128_carveout(nullptr);
        detail::ensure_mxfp8_k128_bf16_carveout(nullptr);
        detail::ensure_mxfp8_add_ln_carveout(nullptr);
        detail::ensure_mxfp8_k384_add_ln_carveout(nullptr);
        detail::ensure_mxfp8_dx_bwd_carveout(nullptr);
        detail::ensure_mxfp8_dw_carveout(nullptr);
    }
}

void launch_mxfp8_dw_fp32(
    const std::uint8_t* dy_e5m2,
    const float* d_scale_dy,
    const std::uint8_t* x_e4m3,
    const float* d_scale_x,
    float* dw_f32,
    int rows,
    int out_dim,
    int in_dim,
    bool accumulate,
    cudaStream_t stream
) {
    if (rows <= 0 || out_dim <= 0 || in_dim <= 0) {
        return;
    }
    if (!accumulate) {
        (void)cudaMemsetAsync(
            dw_f32,
            0,
            static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(in_dim) * sizeof(float),
            stream
        );
    }
    detail::ensure_mxfp8_dw_carveout(stream);
    const int m_tiles = out_dim / 128;
    const int n_tiles = in_dim / 128;
    const int mn_tiles = m_tiles * n_tiles;
    const int k_tiles = (rows + 127) / 128;
    const int target_ctas = detail::query_sm_count();
    int split_k = target_ctas / mn_tiles;
    if (split_k < 1) {
        split_k = 1;
    }
    if (split_k > k_tiles) {
        split_k = k_tiles;
    }
    const dim3 grid(static_cast<unsigned int>(mn_tiles), static_cast<unsigned int>(split_k));
    mxfp8_dw_splitk_kernel<<<
        grid,
        256U,
        static_cast<std::size_t>(detail::kDwDynSmemBytes),
        stream>>>(dy_e5m2, d_scale_dy, x_e4m3, d_scale_x, dw_f32, rows, out_dim, in_dim);
}

}  // namespace hydra3::kernels
