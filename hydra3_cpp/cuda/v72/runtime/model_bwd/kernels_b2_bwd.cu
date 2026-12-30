#include "bwd_kernel_decls.cuh"

namespace hydra3::v72 {

// Block-reduced B2 untranspose backward: eliminates 8,700-way global atomicAdd collision on 3 floats!
__global__ void __launch_bounds__(256, 4) v72_b2_untranspose_bwd_kernel(
    const float* d_b3_34,
    float* d_b34_3,
    float* d_bias3_io,
    int batch
) {
    const Sz idx = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    const Sz total = static_cast<Sz>(batch) * 102U;
    float b0 = 0.0F;
    float b1 = 0.0F;
    float b2 = 0.0F;
    if (idx < total) {
        const Sz b = idx / 102U;
        const Sz rem = idx - b * 102U;
        const Sz opp = rem / 34U;
        const Sz f = rem - opp * 34U;
        const float v = d_b3_34[idx];
        d_b34_3[(b * 34U + f) * 3U + opp] = v;
        if (opp == 0U) {
            b0 = v;
        } else if (opp == 1U) {
            b1 = v;
        } else {
            b2 = v;
        }
    }
    __shared__ float s_b[3][8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        b0 += __shfl_xor_sync(0xFFFFFFFFU, b0, off);
        b1 += __shfl_xor_sync(0xFFFFFFFFU, b1, off);
        b2 += __shfl_xor_sync(0xFFFFFFFFU, b2, off);
    }
    const int tid = static_cast<int>(threadIdx.x);
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        s_b[0][w] = b0;
        s_b[1][w] = b1;
        s_b[2][w] = b2;
    }
    __syncthreads();
    if (tid < 3) {
        const float tot = s_b[tid][0] + s_b[tid][1] + s_b[tid][2] + s_b[tid][3] + s_b[tid][4] +
            s_b[tid][5] + s_b[tid][6] + s_b[tid][7];
        if (tot != 0.0F) {
            atomicAdd(d_bias3_io + tid, tot);
        }
    }
}

// Single-pass fused B2a wait + B2b danger (+ optional ReadingTarget tile) backward (untranspose +
// dB + dW + dX + scatter-add into d_encoded_f32): shares 1 ws.tiles read & 1 d_encoded_f32 RMW
// across all 6..9 outputs and eliminates N=3 align1 GEMMs + scatter_add_slices (STACK: 0).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
constexpr int kB2ProjBwdMinBlocks = 6;
#else
constexpr int kB2ProjBwdMinBlocks = 4;
#endif
__global__ void __launch_bounds__(128, kB2ProjBwdMinBlocks) v72_b2_proj_bwd_scatter_kernel(
    B2ProjBwdScatterArgs a
) {
    alignas(16) __shared__ Bf16 s_w[9][128];
    alignas(16) __shared__ float s_dw[4][128];
    __shared__ float s_db[4][9];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_base = static_cast<int>(blockIdx.y) * 128;
    const int col_t = col_base + tid;
    const int col_v = col_base + lane * 4;
    const bool col_ok = (col_t < a.width);
    const bool vec_ok = (col_v < a.width);
    const bool has_wait = (a.d_wait_b3_34 != nullptr);
    const bool has_danger = (a.d_danger_b3_34 != nullptr);
    const bool has_rt = (a.d_read_tile_b34_3 != nullptr);
    const Sz wu = static_cast<Sz>(a.width);

    if (col_ok) {
        if (has_wait) {
#pragma unroll
            for (int n = 0; n < 3; ++n) {
                s_w[n][tid] = __ldg(a.w_wait + static_cast<Sz>(n) * wu + static_cast<Sz>(col_t));
            }
        }
        if (has_danger) {
#pragma unroll
            for (int n = 0; n < 3; ++n) {
                s_w[3 + n][tid] =
                    __ldg(a.w_danger + static_cast<Sz>(n) * wu + static_cast<Sz>(col_t));
            }
        }
        if (has_rt) {
#pragma unroll
            for (int n = 0; n < 3; ++n) {
                s_w[6 + n][tid] =
                    __ldg(a.w_read_tile + static_cast<Sz>(n) * wu + static_cast<Sz>(col_t));
            }
        }
    }
    const bool do_db = (blockIdx.y == 0U);
    if (do_db && lane < 9) {
        s_db[warp][lane] = 0.0F;
    }
    __syncthreads();

    float dw_w[3][4]{};
    float dw_d[3][4]{};
    float dw_rt[3][4]{};
    const int total_rows = a.batch * 34;
    const int row_stride = static_cast<int>(gridDim.x) * 4;

    for (int r = static_cast<int>(blockIdx.x) * 4 + warp; r < total_rows; r += row_stride) {
        const Sz b = static_cast<Sz>(r / 34);
        const Sz f = static_cast<Sz>(r) - b * 34U;
        const Sz b3_off = b * 102U + f;

        float xv[4];
        if (vec_ok) {
            load_bf16_vec_bwd<4>(a.tiles + static_cast<Sz>(r) * wu + static_cast<Sz>(col_v), xv);
        }
        float dxv[4] = {0.0F, 0.0F, 0.0F, 0.0F};

        if (has_wait) {
            const float dy0 = __ldg(a.d_wait_b3_34 + b3_off);
            const float dy1 = __ldg(a.d_wait_b3_34 + b3_off + 34U);
            const float dy2 = __ldg(a.d_wait_b3_34 + b3_off + 68U);
            if (do_db && lane == 0) {
                s_db[warp][0] += dy0;
                s_db[warp][1] += dy1;
                s_db[warp][2] += dy2;
            }
            if (vec_ok) {
                const float dy[3] = {dy0, dy1, dy2};
#pragma unroll
                for (int n = 0; n < 3; ++n) {
                    float wv[4];
                    load_bf16_smem_vec_bwd<4>(&s_w[n][lane * 4], wv);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dxv[i] = fmaf(dy[n], wv[i], dxv[i]);
                        dw_w[n][i] = fmaf(dy[n], xv[i], dw_w[n][i]);
                    }
                }
            }
        }
        if (has_danger) {
            const float dy0 = __ldg(a.d_danger_b3_34 + b3_off);
            const float dy1 = __ldg(a.d_danger_b3_34 + b3_off + 34U);
            const float dy2 = __ldg(a.d_danger_b3_34 + b3_off + 68U);
            if (do_db && lane == 0) {
                s_db[warp][3] += dy0;
                s_db[warp][4] += dy1;
                s_db[warp][5] += dy2;
            }
            if (vec_ok) {
                const float dy[3] = {dy0, dy1, dy2};
#pragma unroll
                for (int n = 0; n < 3; ++n) {
                    float wv[4];
                    load_bf16_smem_vec_bwd<4>(&s_w[3 + n][lane * 4], wv);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dxv[i] = fmaf(dy[n], wv[i], dxv[i]);
                        dw_d[n][i] = fmaf(dy[n], xv[i], dw_d[n][i]);
                    }
                }
            }
        }
        if (has_rt) {
            const float* drt_row = a.d_read_tile_b34_3 + static_cast<Sz>(r) * 3U;
            const float dy0 = __ldg(drt_row + 0);
            const float dy1 = __ldg(drt_row + 1);
            const float dy2 = __ldg(drt_row + 2);
            if (do_db && lane == 0) {
                s_db[warp][6] += dy0;
                s_db[warp][7] += dy1;
                s_db[warp][8] += dy2;
            }
            if (vec_ok) {
                const float dy[3] = {dy0, dy1, dy2};
#pragma unroll
                for (int n = 0; n < 3; ++n) {
                    float wv[4];
                    load_bf16_smem_vec_bwd<4>(&s_w[6 + n][lane * 4], wv);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dxv[i] = fmaf(dy[n], wv[i], dxv[i]);
                        dw_rt[n][i] = fmaf(dy[n], xv[i], dw_rt[n][i]);
                    }
                }
            }
        }

        if (vec_ok) {
            float* enc_dst = a.d_encoded_f32_io + (b * 39U + f) * wu + static_cast<Sz>(col_v);
            float4 cur = *reinterpret_cast<const float4*>(enc_dst);
            cur.x += dxv[0];
            cur.y += dxv[1];
            cur.z += dxv[2];
            cur.w += dxv[3];
            *reinterpret_cast<float4*>(enc_dst) = cur;
        }
    }

    auto flush_dw_row = [&](float v0, float v1, float v2, float v3, float* dw_row) {
        if (vec_ok) {
            s_dw[warp][lane * 4 + 0] = v0;
            s_dw[warp][lane * 4 + 1] = v1;
            s_dw[warp][lane * 4 + 2] = v2;
            s_dw[warp][lane * 4 + 3] = v3;
        }
        __syncthreads();
        if (col_ok) {
            const float tot = s_dw[0][tid] + s_dw[1][tid] + s_dw[2][tid] + s_dw[3][tid];
            if (tot != 0.0F) {
                atomicAdd(dw_row + static_cast<Sz>(col_t), tot);
            }
        }
        __syncthreads();
    };

    if (has_wait) {
#pragma unroll
        for (int n = 0; n < 3; ++n) {
            flush_dw_row(
                dw_w[n][0],
                dw_w[n][1],
                dw_w[n][2],
                dw_w[n][3],
                a.dw_wait_f32_io + static_cast<Sz>(n) * wu
            );
        }
    }
    if (has_danger) {
#pragma unroll
        for (int n = 0; n < 3; ++n) {
            flush_dw_row(
                dw_d[n][0],
                dw_d[n][1],
                dw_d[n][2],
                dw_d[n][3],
                a.dw_danger_f32_io + static_cast<Sz>(n) * wu
            );
        }
    }
    if (has_rt) {
#pragma unroll
        for (int n = 0; n < 3; ++n) {
            flush_dw_row(
                dw_rt[n][0],
                dw_rt[n][1],
                dw_rt[n][2],
                dw_rt[n][3],
                a.dw_read_tile_f32_io + static_cast<Sz>(n) * wu
            );
        }
    }

    if (do_db) {
        __syncthreads();
        if (tid < 3 && has_wait) {
            const float tot = s_db[0][tid] + s_db[1][tid] + s_db[2][tid] + s_db[3][tid];
            if (tot != 0.0F) {
                atomicAdd(a.db_wait_f32_io + tid, tot);
            }
        } else if (tid >= 3 && tid < 6 && has_danger) {
            const float tot = s_db[0][tid] + s_db[1][tid] + s_db[2][tid] + s_db[3][tid];
            if (tot != 0.0F) {
                atomicAdd(a.db_danger_f32_io + (tid - 3), tot);
            }
        } else if (tid >= 6 && tid < 9 && has_rt) {
            const float tot = s_db[0][tid] + s_db[1][tid] + s_db[2][tid] + s_db[3][tid];
            if (tot != 0.0F) {
                atomicAdd(a.db_read_tile_f32_io + (tid - 6), tot);
            }
        }
    }
}

[[nodiscard]] bool try_launch_b2_proj_bwd_scatter(
    const B2ProjBwdScatterArgs& a,
    cudaStream_t stream
) {
    if (!gh200::v72_use_gh200_opt()) {
        return false;
    }
    if (a.batch <= 0 ||
        (a.d_wait_b3_34 == nullptr && a.d_danger_b3_34 == nullptr &&
         a.d_read_tile_b34_3 == nullptr)) {
        return true;
    }
    if ((a.width & 7) != 0 || a.width <= 0 || a.width > 1024 || a.tiles == nullptr ||
        a.d_encoded_f32_io == nullptr || !al16_bwd(a.tiles) || !al16_bwd(a.d_encoded_f32_io)) {
        return false;
    }
    if (a.d_wait_b3_34 != nullptr &&
        (a.w_wait == nullptr || a.dw_wait_f32_io == nullptr || a.db_wait_f32_io == nullptr ||
         !al16_bwd(a.w_wait))) {
        return false;
    }
    if (a.d_danger_b3_34 != nullptr &&
        (a.w_danger == nullptr || a.dw_danger_f32_io == nullptr || a.db_danger_f32_io == nullptr ||
         !al16_bwd(a.w_danger))) {
        return false;
    }
    if (a.d_read_tile_b34_3 != nullptr &&
        (a.w_read_tile == nullptr || a.dw_read_tile_f32_io == nullptr ||
         a.db_read_tile_f32_io == nullptr || !al16_bwd(a.w_read_tile))) {
        return false;
    }
    const int total_rows = a.batch * 34;
    const unsigned int gy = static_cast<unsigned int>((a.width + 127) / 128);
    const unsigned int raw_gx = static_cast<unsigned int>((total_rows + 3) / 4);
    const unsigned int gx = (raw_gx < 256U) ? raw_gx : 256U;
    v72_b2_proj_bwd_scatter_kernel<<<dim3(gx, gy, 1U), 128U, 0U, stream>>>(a);
    detail::ck_cuda(cudaGetLastError(), "v72_b2_proj_bwd_scatter");
    return true;
}

}  // namespace hydra3::v72
