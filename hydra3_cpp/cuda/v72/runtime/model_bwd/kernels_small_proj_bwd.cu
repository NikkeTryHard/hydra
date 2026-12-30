#include "bwd_kernel_decls.cuh"

namespace hydra3::v72 {

// Single-pass fused small-N (N in {1, 4, 12}) backward for dX, dW, and dB directly from FP32 dY:
// eliminates bias-reduce, f32->bf16 cast, pad memset, and both Turing cutlass_75_align1 GEMMs.
template <int kN, int kVec>
__global__ void __launch_bounds__(128, 4) v72_small_out_proj_bwd_kernel(SmallOutProjBwdArgs a) {
    constexpr int kThreadsPerRow = 128 / kVec;
    constexpr int kRowsPerCta = 128 / kThreadsPerRow;
    alignas(16) __shared__ Bf16 s_w[kN][128];
    alignas(16) __shared__ float s_dw[kRowsPerCta][128];
    __shared__ float s_db[kRowsPerCta][kN];

    const int tid = static_cast<int>(threadIdx.x);
    const int rg = tid / kThreadsPerRow;
    const int rl = tid & (kThreadsPerRow - 1);
    const int col_base = static_cast<int>(blockIdx.y) * 128;
    const int col_t = col_base + tid;
    const int col_v = col_base + rl * kVec;
    const bool col_ok = (col_t < a.width);
    const bool vec_ok = (col_v < a.width);
    const bool do_dx = (a.dx_bf16_io != nullptr);
    const Sz wu = static_cast<Sz>(a.width);

    if (do_dx && col_ok) {
#pragma unroll
        for (int n = 0; n < kN; ++n) {
            s_w[n][tid] = __ldg(a.w_bf16 + static_cast<Sz>(n) * wu + static_cast<Sz>(col_t));
        }
    }
    __syncthreads();

    float dw[kN][kVec]{};
    float db[kN]{};
    const bool do_db = (blockIdx.y == 0U && a.db_f32_io != nullptr);
    const int row_stride = static_cast<int>(gridDim.x) * kRowsPerCta;

    for (int r = static_cast<int>(blockIdx.x) * kRowsPerCta + rg; r < a.rows; r += row_stride) {
        float dy[kN];
        const float* dy_row = a.dy_f32 + static_cast<Sz>(r) * static_cast<Sz>(kN);
#pragma unroll
        for (int n = 0; n < kN; ++n) {
            dy[n] = __ldg(dy_row + n);
        }
        if (do_db && rl == 0) {
#pragma unroll
            for (int n = 0; n < kN; ++n) {
                db[n] += dy[n];
            }
        }
        if (vec_ok) {
            const Sz off = static_cast<Sz>(r) * wu + static_cast<Sz>(col_v);
            float xv[kVec];
            load_bf16_vec_bwd<kVec>(a.x_bf16 + off, xv);
            if (do_dx) {
                float dxv[kVec]{};
                if (a.accum_dx) {
                    load_bf16_vec_bwd<kVec>(a.dx_bf16_io + off, dxv);
                }
#pragma unroll
                for (int n = 0; n < kN; ++n) {
                    float wv[kVec];
                    load_bf16_smem_vec_bwd<kVec>(&s_w[n][rl * kVec], wv);
#pragma unroll
                    for (int i = 0; i < kVec; ++i) {
                        dxv[i] = fmaf(dy[n], wv[i], dxv[i]);
                        dw[n][i] = fmaf(dy[n], xv[i], dw[n][i]);
                    }
                }
                store_bf16_vec_bwd<kVec>(a.dx_bf16_io + off, dxv);
            } else {
#pragma unroll
                for (int n = 0; n < kN; ++n) {
#pragma unroll
                    for (int i = 0; i < kVec; ++i) {
                        dw[n][i] = fmaf(dy[n], xv[i], dw[n][i]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int n = 0; n < kN; ++n) {
        if (vec_ok) {
#pragma unroll
            for (int i = 0; i < kVec; ++i) {
                s_dw[rg][rl * kVec + i] = dw[n][i];
            }
        }
        __syncthreads();
        if (col_ok) {
            float tot = 0.0F;
#pragma unroll
            for (int g = 0; g < kRowsPerCta; ++g) {
                tot += s_dw[g][tid];
            }
            if (tot != 0.0F) {
                atomicAdd(a.dw_f32_io + static_cast<Sz>(n) * wu + static_cast<Sz>(col_t), tot);
            }
        }
        __syncthreads();
    }

    if (do_db) {
        if (rl == 0) {
#pragma unroll
            for (int n = 0; n < kN; ++n) {
                s_db[rg][n] = db[n];
            }
        }
        __syncthreads();
        if (tid < kN) {
            float tot = 0.0F;
#pragma unroll
            for (int g = 0; g < kRowsPerCta; ++g) {
                tot += s_db[g][tid];
            }
            if (tot != 0.0F) {
                atomicAdd(a.db_f32_io + tid, tot);
            }
        }
    }
}

void launch_v72_small_out_proj_bwd_kernel_impl(
    int kN,
    int kVec,
    const SmallOutProjBwdArgs& a,
    unsigned int gx,
    unsigned int gy,
    cudaStream_t stream
) {
    const dim3 grid(gx, gy, 1U);
    if (kN == 4 && kVec == 4) {
        v72_small_out_proj_bwd_kernel<4, 4><<<grid, 128U, 0U, stream>>>(a);
    } else if (kN == 12 && kVec == 2) {
        v72_small_out_proj_bwd_kernel<12, 2><<<grid, 128U, 0U, stream>>>(a);
    } else if (kN == 1 && kVec == 8) {
        v72_small_out_proj_bwd_kernel<1, 8><<<grid, 128U, 0U, stream>>>(a);
    } else if (kN == 8 && kVec == 2) {
        v72_small_out_proj_bwd_kernel<8, 2><<<grid, 128U, 0U, stream>>>(a);
    } else if (kN == 3 && kVec == 4) {
        v72_small_out_proj_bwd_kernel<3, 4><<<grid, 128U, 0U, stream>>>(a);
    }
}

}  // namespace hydra3::v72
