#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <mutex>

#include "detail/bf16_mma_common.cuh"
#include "detail/mxfp8_common.cuh"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

// High-throughput BF16 Split-K weight-gradient GEMM (sm_80+ and sm_120a):
//   C_f32[M, N] += A_bf16^T @ B_bf16
// where A_bf16 is [K, M] row-major BF16 (dY), B_bf16 is [K, N] row-major BF16 (X),
// and M, N are positive multiples of 128. Uses BM=128, BN=128, BK=64, 3-stage
// cp.async.cg (96 KiB dynamic SMEM, 1 CTA/SM), hardware ldmatrix.m8n8.x4.trans
// for both transposed operands, mma.m16n8k16.f32.bf16.bf16.f32, and direct
// vectorized FP32 reduction epilogue (no separate split-K reduction kernel).
__global__ __launch_bounds__(256, 1) void bf16_dw_splitk_kernel(
    const __nv_bfloat16* __restrict__ A_bf16,
    const __nv_bfloat16* __restrict__ B_bf16,
    float* __restrict__ C_f32,
    int K,
    int M,
    int N
) {
    using detail::sc_cp_async_cg_16;
    using detail::sc_ldmatrix_x4_trans;
    using detail::sc_mma_bf16;
    using detail::sc_red_global_add_v2_f32;

    constexpr int kBM = 128;
    constexpr int kBN = 128;
    constexpr int kBK = 64;
    constexpr int kRowBytes = kBM * 2;  // 128 BF16 = 256 B = 16 x 16B chunks
    constexpr std::uint32_t kStageBytes = static_cast<std::uint32_t>(kBK * kRowBytes);  // 16 KiB

    extern __shared__ std::uint8_t smem_raw[];
    std::uint8_t* sA0 = smem_raw;  // 3 stages x 16 KiB = 48 KiB
    std::uint8_t* sB0 = sA0 + static_cast<std::size_t>(3U * kStageBytes);  // 48 KiB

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
    const int kt_start = static_cast<int>(
        (static_cast<std::int64_t>(k_tiles) * static_cast<std::int64_t>(sk)) / split_k
    );
    const int kt_end = static_cast<int>(
        (static_cast<std::int64_t>(k_tiles) * static_cast<std::int64_t>(sk + 1)) / split_k
    );
    const int n_steps = kt_end - kt_start;
    if (n_steps <= 0) {
        return;
    }

    const auto sA_base0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(sA0));
    const auto sB_base0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(sB0));

    // 256 threads load 64 rows x 16 chunks = 1024 chunks (4 chunks per thread per matrix).
    const int load_c = tid & 15;  // 0..15 (16B chunk = 8 BF16)
    const int load_r0 = tid >> 4;  // 0..15 (16 rows per iteration)
    const __nv_bfloat16* A_col = A_bf16 + static_cast<std::size_t>(m_tile * kBM + load_c * 8);
    const __nv_bfloat16* B_col = B_bf16 + static_cast<std::size_t>(n_tile * kBN + load_c * 8);

    auto issue_ab = [&](int stage, int kt) {
        const std::uint32_t stage_off = static_cast<std::uint32_t>(stage) * kStageBytes;
        const std::uint32_t ba = sA_base0 + stage_off;
        const std::uint32_t bb = sB_base0 + stage_off;
        const int kb = kt * kBK;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = load_r0 + s * 16;
            const int gk = kb + r;
            const int c_swiz = load_c ^ (r & 7);
            const std::uint32_t off = static_cast<std::uint32_t>(r * kRowBytes + (c_swiz << 4));
            if (gk < K) {
                sc_cp_async_cg_16(
                    ba + off,
                    A_col + static_cast<std::size_t>(gk) * static_cast<std::size_t>(M)
                );
                sc_cp_async_cg_16(
                    bb + off,
                    B_col + static_cast<std::size_t>(gk) * static_cast<std::size_t>(N)
                );
            } else {
                const std::size_t zero_off = static_cast<std::size_t>(stage_off + off);
                *reinterpret_cast<uint4*>(sA0 + zero_off) = make_uint4(0U, 0U, 0U, 0U);
                *reinterpret_cast<uint4*>(sB0 + zero_off) = make_uint4(0U, 0U, 0U, 0U);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    issue_ab(0, kt_start);
    if (n_steps > 1) {
        issue_ab(1, kt_start + 1);
    }

    // 4x2 warp tiling over 128x128: each warp computes 32x64 (2 m-tiles x 8 n-tiles).
    const int warp_m_tile = warp >> 1;  // 0..3
    const int warp_n_tile = warp & 1;  // 0..1
    const int warp_m_ch = warp_m_tile * 4;  // 0, 4, 8, 12 (8-BF16 chunks)
    const int warp_n_ch = warp_n_tile * 8;  // 0, 8 (8-BF16 chunks)

    // Transposed ldmatrix.m8n8.x4.trans lane coordinates:
    // A[k][m] -> m16n8k16 A(m, k): M0=(k0..7,m0..7), M1=(k0..7,m8..15),
    //                              M2=(k8..15,m0..7), M3=(k8..15,m8..15).
    const int at_lane_k = ((lane >> 4) << 3) + (lane & 7);
    const int at_lane_m_ch = (lane >> 3) & 1;
    // B[k][n] -> 2x m16n8k16 B(k, n): M0=(k0..7,n0..7), M1=(k8..15,n0..7),
    //                                 M2=(k0..7,n8..15), M3=(k8..15,n8..15).
    const int bt_lane_k = lane & 15;
    const int bt_lane_n_ch = lane >> 4;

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
            const int k_base = ks * 16;
            const int ka = k_base + at_lane_k;
            const int ka_swiz = ka & 7;
            const int kb_row = k_base + bt_lane_k;
            const int kb_swiz = kb_row & 7;

            std::uint32_t a_reg[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int m_ch = (warp_m_ch + mi * 2 + at_lane_m_ch) ^ ka_swiz;
                sc_ldmatrix_x4_trans(
                    a_reg[mi][0],
                    a_reg[mi][1],
                    a_reg[mi][2],
                    a_reg[mi][3],
                    cur_sA + static_cast<std::uint32_t>(ka * kRowBytes + (m_ch << 4))
                );
            }

#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int n_ch = (warp_n_ch + pair * 2 + bt_lane_n_ch) ^ kb_swiz;
                std::uint32_t b00 = 0U;
                std::uint32_t b01 = 0U;
                std::uint32_t b10 = 0U;
                std::uint32_t b11 = 0U;
                sc_ldmatrix_x4_trans(
                    b00,
                    b01,
                    b10,
                    b11,
                    cur_sB + static_cast<std::uint32_t>(kb_row * kRowBytes + (n_ch << 4))
                );
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    sc_mma_bf16(
                        acc[mi][pair * 2 + 0][0],
                        acc[mi][pair * 2 + 0][1],
                        acc[mi][pair * 2 + 0][2],
                        acc[mi][pair * 2 + 0][3],
                        a_reg[mi][0],
                        a_reg[mi][1],
                        a_reg[mi][2],
                        a_reg[mi][3],
                        b00,
                        b01
                    );
                    sc_mma_bf16(
                        acc[mi][pair * 2 + 1][0],
                        acc[mi][pair * 2 + 1][1],
                        acc[mi][pair * 2 + 1][2],
                        acc[mi][pair * 2 + 1][3],
                        a_reg[mi][0],
                        a_reg[mi][1],
                        a_reg[mi][2],
                        a_reg[mi][3],
                        b10,
                        b11
                    );
                }
            }
        }
        __syncthreads();
        pre_s = cur_s;
        cur_s = (cur_s == 2) ? 0 : (cur_s + 1);
    }

    const int g_row = lane >> 2;
    const int g_col = (lane & 3) * 2;
    const int m_base = m_tile * kBM + warp_m_tile * 32 + g_row;
    const int n_base = n_tile * kBN + warp_n_tile * 64 + g_col;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_base + mi * 16;
        const int r1 = r0 + 8;
        float* row0 = C_f32 + static_cast<std::size_t>(r0) * static_cast<std::size_t>(N) +
            static_cast<std::size_t>(n_base);
        float* row1 = C_f32 + static_cast<std::size_t>(r1) * static_cast<std::size_t>(N) +
            static_cast<std::size_t>(n_base);
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c = ni * 8;
            sc_red_global_add_v2_f32(row0 + c, acc[mi][ni][0], acc[mi][ni][1]);
            sc_red_global_add_v2_f32(row1 + c, acc[mi][ni][2], acc[mi][ni][3]);
        }
    }
}

}  // namespace

namespace detail {

void ensure_bf16_dw_splitk_carveout(cudaStream_t stream) noexcept {
    static std::once_flag once;
    if (stream_is_capturing(stream)) {
        return;
    }
    std::call_once(once, []() {
        set_dyn_smem_and_carveout(
            reinterpret_cast<const void*>(bf16_dw_splitk_kernel),
            kBf16DwDynSmemBytes
        );
    });
}

}  // namespace detail

void launch_bf16_dw_fp32(
    const __nv_bfloat16* dy_bf16,
    const __nv_bfloat16* x_bf16,
    float* dw_f32,
    int rows,
    int out_dim,
    int in_dim,
    bool accumulate,
    cudaStream_t stream
) {
    if (rows <= 0 || out_dim <= 0 || in_dim <= 0 || (out_dim % 128) != 0 || (in_dim % 128) != 0) {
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
    detail::ensure_bf16_dw_splitk_carveout(stream);
    const int m_tiles = out_dim / 128;
    const int n_tiles = in_dim / 128;
    const int mn_tiles = m_tiles * n_tiles;
    const int k_tiles = (rows + 63) / 64;
    const int target_ctas = detail::query_sm_count();
    int split_k = target_ctas / mn_tiles;
    if (split_k < 1) {
        split_k = 1;
    }
    if (split_k > k_tiles) {
        split_k = k_tiles;
    }
    const dim3 grid(static_cast<unsigned int>(mn_tiles), static_cast<unsigned int>(split_k));
    bf16_dw_splitk_kernel<<<
        grid,
        256U,
        static_cast<std::size_t>(detail::kBf16DwDynSmemBytes),
        stream>>>(dy_bf16, x_bf16, dw_f32, rows, out_dim, in_dim);
}

}  // namespace hydra3::kernels
