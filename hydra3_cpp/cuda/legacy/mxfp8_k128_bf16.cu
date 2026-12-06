#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "detail/mxfp8_common.cuh"
#include "hydra3/kernels.cuh"

namespace hydra3::kernels {

namespace {

// Persistent K=128 MXFP8 GEMM -> BF16 (E5M2 x E4M3 for attn_o_dx or E4M3 x E4M3
// for tiles_proj) with zero-SMEM register-transposed STG.128 stores.
template <bool kIsE5M2>
__global__ __launch_bounds__(256, 2) void mxfp8_k128_bf16_persistent_kernel(
    const std::uint8_t* __restrict__ A,
    const float* __restrict__ d_scale_a,
    const std::uint8_t* __restrict__ B,
    const float* __restrict__ d_scale_b,
    __nv_bfloat16* __restrict__ C_bf16,
    int M,
    int N
) {
#if HYDRA3_SM120A_MXFP8
    using detail::cp_async_cg_16;
    using detail::ldmatrix_x4;
    using detail::mma_mxfp8_e4m3_e4m3;
    using detail::mma_mxfp8_e5m2_e4m3;
    using detail::transpose_4x4_u32;

    constexpr int kBM = 128;
    constexpr int kBN = 128;
    constexpr int kBK = 128;

    __shared__ alignas(128) std::uint8_t sB[kBN * kBK];
    __shared__ alignas(128) std::uint8_t sA[2][kBM * kBK];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_block = static_cast<int>(blockIdx.x) * kBN;
    const int m_worker = static_cast<int>(blockIdx.y);
    const int m_stride = static_cast<int>(gridDim.y);
    const int m_tiles = (M + kBM - 1) / kBM;
    if (m_worker >= m_tiles) {
        return;
    }

    const auto sB_base = static_cast<std::uint32_t>(__cvta_generic_to_shared(sB));
    const auto sA_base0 = static_cast<std::uint32_t>(__cvta_generic_to_shared(sA[0]));
    const auto sA_base1 = static_cast<std::uint32_t>(__cvta_generic_to_shared(sA[1]));

    const int load_c = tid & 7;
    const int load_r0 = tid >> 3;

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int r = load_r0 + s * 32;
        const int c_swiz = load_c ^ (r & 7);
        cp_async_cg_16(
            sB_base + static_cast<std::uint32_t>(r * kBK + (c_swiz << 4)),
            B + static_cast<std::size_t>(n_block + r) * kBK + static_cast<std::size_t>(load_c << 4)
        );
    }

    auto issue_a = [&](int stage, int mt) {
        const std::uint32_t base = (stage == 0) ? sA_base0 : sA_base1;
        const int mb = mt * kBM;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = load_r0 + s * 32;
            const int gr = mb + r;
            const int c_swiz = load_c ^ (r & 7);
            if (gr < M) {
                cp_async_cg_16(
                    base + static_cast<std::uint32_t>(r * kBK + (c_swiz << 4)),
                    A + static_cast<std::size_t>(gr) * kBK + static_cast<std::size_t>(load_c << 4)
                );
            } else {
                *reinterpret_cast<uint4*>(sA[stage] + r * kBK + (c_swiz << 4)) =
                    make_uint4(0U, 0U, 0U, 0U);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    issue_a(0, m_worker);

    const int warp_m = (warp >> 1) * 32;
    const int warp_n = (warp & 1) * 64;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) << 3) + (lane & 7);
    const int b_lane_c = (lane >> 3) & 1;

    const float alpha = (*d_scale_a) * (*d_scale_b);
    const int g_row = lane >> 2;
    const int q_id = lane & 3;

    int stage = 0;
    for (int mt = m_worker; mt < m_tiles; mt += m_stride) {
        const int next_mt = mt + m_stride;
        if (next_mt < m_tiles) {
            issue_a(stage ^ 1, next_mt);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        const std::uint32_t cur_sA = (stage == 0) ? sA_base0 : sA_base1;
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

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_chunk = ks * 2;
            std::uint32_t a_reg[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r = warp_m + mi * 16 + a_lane_r;
                const int c = (k_chunk + a_lane_c) ^ (r & 7);
                ldmatrix_x4(
                    a_reg[mi][0],
                    a_reg[mi][1],
                    a_reg[mi][2],
                    a_reg[mi][3],
                    cur_sA + static_cast<std::uint32_t>(r * kBK + (c << 4))
                );
            }
            std::uint32_t b_reg[8][2];
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int n = warp_n + pair * 16 + b_lane_r;
                const int c = (k_chunk + b_lane_c) ^ (n & 7);
                ldmatrix_x4(
                    b_reg[pair * 2 + 0][0],
                    b_reg[pair * 2 + 0][1],
                    b_reg[pair * 2 + 1][0],
                    b_reg[pair * 2 + 1][1],
                    sB_base + static_cast<std::uint32_t>(n * kBK + (c << 4))
                );
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    if constexpr (kIsE5M2) {
                        mma_mxfp8_e5m2_e4m3(
                            acc[mi][ni][0],
                            acc[mi][ni][1],
                            acc[mi][ni][2],
                            acc[mi][ni][3],
                            a_reg[mi][0],
                            a_reg[mi][1],
                            a_reg[mi][2],
                            a_reg[mi][3],
                            b_reg[ni][0],
                            b_reg[ni][1]
                        );
                    } else {
                        mma_mxfp8_e4m3_e4m3(
                            acc[mi][ni][0],
                            acc[mi][ni][1],
                            acc[mi][ni][2],
                            acc[mi][ni][3],
                            a_reg[mi][0],
                            a_reg[mi][1],
                            a_reg[mi][2],
                            a_reg[mi][3],
                            b_reg[ni][0],
                            b_reg[ni][1]
                        );
                    }
                }
            }
        }

        const int mb = mt * kBM;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int gr = mb + warp_m + mi * 16 + g_row + sub * 8;
                const bool valid = (gr < M);
                std::uint32_t out_bf[8];
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const __nv_bfloat162 v = __floats2bfloat162_rn(
                        acc[mi][ni][sub * 2 + 0] * alpha,
                        acc[mi][ni][sub * 2 + 1] * alpha
                    );
                    std::memcpy(&out_bf[ni], &v, sizeof(v));
                }
                const uint4 st0 =
                    transpose_4x4_u32(make_uint4(out_bf[0], out_bf[1], out_bf[2], out_bf[3]), q_id);
                const uint4 st1 =
                    transpose_4x4_u32(make_uint4(out_bf[4], out_bf[5], out_bf[6], out_bf[7]), q_id);
                if (valid) {
                    const std::size_t row_off =
                        static_cast<std::size_t>(gr) * static_cast<std::size_t>(N) + n_block +
                        warp_n;
                    *reinterpret_cast<uint4*>(C_bf16 + row_off + q_id * 8) = st0;
                    *reinterpret_cast<uint4*>(C_bf16 + row_off + 32 + q_id * 8) = st1;
                }
            }
        }
        __syncthreads();
        stage ^= 1;
    }
#else
    (void)A;
    (void)d_scale_a;
    (void)B;
    (void)d_scale_b;
    (void)C_bf16;
    (void)M;
    (void)N;
#endif
}

}  // namespace

namespace detail {

void ensure_mxfp8_k128_bf16_carveout(cudaStream_t stream) noexcept {
    static std::once_flag once;
    if (stream_is_capturing(stream)) {
        return;
    }
    std::call_once(once, []() {
        set_smem_carveout_100(
            reinterpret_cast<const void*>(mxfp8_k128_bf16_persistent_kernel<true>)
        );
        set_smem_carveout_100(
            reinterpret_cast<const void*>(mxfp8_k128_bf16_persistent_kernel<false>)
        );
    });
}

}  // namespace detail

void launch_mxfp8_k128_dx_bf16(
    const std::uint8_t* dy_e5m2,
    const float* d_scale_dy,
    const std::uint8_t* wt_e4m3,
    const float* d_scale_w,
    __nv_bfloat16* dx_bf16,
    int rows,
    cudaStream_t stream
) {
    if (rows <= 0) {
        return;
    }
    detail::ensure_mxfp8_k128_bf16_carveout(stream);
    const int m_tiles = (rows + 127) / 128;
    const int max_workers = detail::query_sm_count() * 2;
    const int workers = (m_tiles < max_workers) ? m_tiles : max_workers;
    const dim3 grid(1U, static_cast<unsigned int>(workers));
    mxfp8_k128_bf16_persistent_kernel<true>
        <<<grid, 256U, 0U, stream>>>(dy_e5m2, d_scale_dy, wt_e4m3, d_scale_w, dx_bf16, rows, 128);
}

void launch_mxfp8_k128_fwd_bf16(
    const std::uint8_t* x_e4m3,
    const float* d_scale_x,
    const std::uint8_t* w_e4m3,
    const float* d_scale_w,
    __nv_bfloat16* out_bf16,
    int rows,
    int out_cols,
    cudaStream_t stream
) {
    if (rows <= 0 || out_cols <= 0) {
        return;
    }
    detail::ensure_mxfp8_k128_bf16_carveout(stream);
    const int n_tiles = out_cols / 128;
    const int m_tiles = (rows + 127) / 128;
    const int max_workers = (detail::query_sm_count() * 2) / n_tiles;
    const int workers = (m_tiles < max_workers) ? m_tiles : ((max_workers > 0) ? max_workers : 1);
    const dim3 grid(static_cast<unsigned int>(n_tiles), static_cast<unsigned int>(workers));
    mxfp8_k128_bf16_persistent_kernel<false><<<grid, 256U, 0U, stream>>>(
        x_e4m3,
        d_scale_x,
        w_e4m3,
        d_scale_w,
        out_bf16,
        rows,
        out_cols
    );
}

}  // namespace hydra3::kernels
