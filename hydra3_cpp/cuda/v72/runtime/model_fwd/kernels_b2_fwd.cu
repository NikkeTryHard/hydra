#include "fwd_common_detail.cuh"

namespace hydra3::v72 {

// Single-pass fused B2a wait + B2b danger (+ optional ReadingTarget tile) forward + bias +
// transpose: shares 1 ws.tiles HBM pass across all 6..9 outputs and kills align1 GEMMs (STACK: 0).
__global__ void __launch_bounds__(128, 4) v72_b2_fused_fwd_kernel(B2FusedFwdArgs a) {
    extern __shared__ uint4 s_w_u4[];
    __shared__ float s_bias[9];

    const int tid = static_cast<int>(threadIdx.x);
    const int w_u4 = a.width >> 3;
    const int half_u4 = 3 * w_u4;
    const bool has_rt =
        (a.w_read_tile != nullptr && a.b_read_tile != nullptr && a.read_tile_out != nullptr);
    const auto* ww_g = reinterpret_cast<const uint4*>(a.w_wait);
    const auto* wd_g = reinterpret_cast<const uint4*>(a.w_danger);
    for (int i = tid; i < half_u4; i += 128) {
        s_w_u4[i] = __ldg(ww_g + i);
        s_w_u4[half_u4 + i] = __ldg(wd_g + i);
    }
    if (has_rt) {
        const auto* wr_g = reinterpret_cast<const uint4*>(a.w_read_tile);
        for (int i = tid; i < half_u4; i += 128) {
            s_w_u4[2 * half_u4 + i] = __ldg(wr_g + i);
        }
    }
    if (tid < 3) {
        s_bias[tid] = __ldg(a.b_wait + tid);
        s_bias[3 + tid] = __ldg(a.b_danger + tid);
        if (has_rt) {
            s_bias[6 + tid] = __ldg(a.b_read_tile + tid);
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_rows = a.batch * 34;
    const int row_stride = static_cast<int>(gridDim.x) * 4;
    const Sz wu = static_cast<Sz>(a.width);

    for (int r = static_cast<int>(blockIdx.x) * 4 + warp; r < total_rows; r += row_stride) {
        float acc[9]{};
        const auto* x_row = reinterpret_cast<const uint4*>(a.tiles + static_cast<Sz>(r) * wu);
        for (int c = lane; c < w_u4; c += 32) {
            const uint4 xv = __ldg(x_row + c);
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
#pragma unroll
            for (int n = 0; n < 6; ++n) {
                acc[n] += dot_f2x4_u4_fwd(x0, x1, x2, x3, s_w_u4[n * w_u4 + c]);
            }
            if (has_rt) {
#pragma unroll
                for (int n = 6; n < 9; ++n) {
                    acc[n] += dot_f2x4_u4_fwd(x0, x1, x2, x3, s_w_u4[n * w_u4 + c]);
                }
            }
        }
#pragma unroll
        for (int n = 0; n < 6; ++n) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[n] += __shfl_down_sync(0xFFFFFFFFU, acc[n], off);
            }
        }
        if (has_rt) {
#pragma unroll
            for (int n = 6; n < 9; ++n) {
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc[n] += __shfl_down_sync(0xFFFFFFFFU, acc[n], off);
                }
            }
        }
        if (lane == 0) {
            const Sz b = static_cast<Sz>(r / 34);
            const Sz f = static_cast<Sz>(r) - b * 34U;
#pragma unroll
            for (int opp = 0; opp < 3; ++opp) {
                const Sz dst_idx = (b * 3U + static_cast<Sz>(opp)) * 34U + f;
                a.wait_out[dst_idx] = acc[opp] + s_bias[opp];
                a.danger_out[dst_idx] = acc[3 + opp] + s_bias[3 + opp];
            }
            if (has_rt) {
                float* rt_dst = a.read_tile_out + static_cast<Sz>(r) * 3U;
                rt_dst[0] = acc[6] + s_bias[6];
                rt_dst[1] = acc[7] + s_bias[7];
                rt_dst[2] = acc[8] + s_bias[8];
            }
        }
    }
}

[[nodiscard]] bool try_launch_b2_fused_fwd(const B2FusedFwdArgs& a, cudaStream_t stream) {
    if (!gh200::v72_use_gh200_opt()) {
        return false;
    }
    if (a.batch <= 0) {
        return true;
    }
    const bool has_rt =
        (a.w_read_tile != nullptr && a.b_read_tile != nullptr && a.read_tile_out != nullptr);
    if ((a.width & 7) != 0 || a.width <= 0 || a.width > 1024 || a.tiles == nullptr ||
        a.w_wait == nullptr || a.b_wait == nullptr || a.w_danger == nullptr ||
        a.b_danger == nullptr || a.wait_out == nullptr || a.danger_out == nullptr ||
        !al16_fwd(a.tiles) || !al16_fwd(a.w_wait) || !al16_fwd(a.w_danger) ||
        (has_rt && !al16_fwd(a.w_read_tile))) {
        return false;
    }
    const int total_rows = a.batch * 34;
    const unsigned int raw_blk = static_cast<unsigned int>((total_rows + 3) / 4);
    const unsigned int blocks = (raw_blk < 1024U) ? raw_blk : 1024U;
    const Sz smem_bytes = (has_rt ? 9U : 6U) * static_cast<Sz>(a.width) * sizeof(Bf16);
    v72_b2_fused_fwd_kernel<<<blocks, 128U, smem_bytes, stream>>>(a);
    detail::ck_cuda(cudaGetLastError(), "v72_b2_fused_fwd");
    return true;
}

}  // namespace hydra3::v72
