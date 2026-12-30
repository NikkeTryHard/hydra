#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"
#include "v72_gh200_heads_edit_detail.cuh"

namespace hydra3::v72::gh200 {
using namespace heads_edit_detail;

// 4A. Vectorized 128-bit 4-Row/CTA SiLU + Bias Backward specialized for cols == 256 (GH200).
//     32 lanes x 1 uint4 = 256 exact -> 0% dead warps (eliminates 75% idle threads!),
//     4.1 KiB bank-conflict-free SMEM, red.global.v4.f32 epilogue, STACK: 0!
__global__ void __launch_bounds__(128, 8) v72_silu_bias_bwd_gh200_w256_kernel(
    SiluBiasBwdGh200Config cfg,
    SiluBiasBwdGh200Views v
) {
    __shared__ float s_db[4][8][33];  // 4,224 B, 0 bank conflicts
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..3 (1 warp per row)
    const int lane = tid & 31;  // 0..31 (32 * 8 = 256 exact)

    float db[8]{};
    const int total_w = static_cast<int>(gridDim.x) * 4;
    const int global_w = static_cast<int>(blockIdx.x) * 4 + warp;
    for (int r = global_w; r < cfg.rows; r += total_w) {
        const Sz off = static_cast<Sz>(r) * 256U;
        const uint4 pu = __ldg(reinterpret_cast<const uint4*>(v.pre + off) + lane);
        const uint4 du = __ldg(reinterpret_cast<const uint4*>(v.d_act + off) + lane);
        ptx::st_global_v4_u32(v.d_pre_out + off + lane * 8, silu_bwd_u4_accum(pu, du, db));
    }

    if (v.d_bias_f32_io != nullptr) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            s_db[warp][k][lane] = db[k];
        }
        __syncthreads();
        if (tid < 64) {
            const int j0 = tid * 4;
            const int idx = j0 >> 3;
            const int k0 = j0 & 7;
            const float t0 =
                s_db[0][k0][idx] + s_db[1][k0][idx] + s_db[2][k0][idx] + s_db[3][k0][idx];
            const float t1 = s_db[0][k0 + 1][idx] + s_db[1][k0 + 1][idx] + s_db[2][k0 + 1][idx] +
                s_db[3][k0 + 1][idx];
            const float t2 = s_db[0][k0 + 2][idx] + s_db[1][k0 + 2][idx] + s_db[2][k0 + 2][idx] +
                s_db[3][k0 + 2][idx];
            const float t3 = s_db[0][k0 + 3][idx] + s_db[1][k0 + 3][idx] + s_db[2][k0 + 3][idx] +
                s_db[3][k0 + 3][idx];
            ptx::red_global_add_v4_f32(v.d_bias_f32_io + j0, t0, t1, t2, t3);
        }
    }
}

__global__ void __launch_bounds__(128, 5) v72_silu_bias_bwd_gh200_w384_kernel(
    SiluBiasBwdGh200Config cfg,
    SiluBiasBwdGh200Views v
) {
    __shared__ float s_db[8][8][50];  // 12.8 KB, 0 bank conflicts
    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;  // 0..7
    const int hl = tid & 15;  // 0..15

    float db0[8]{};
    float db1[8]{};
    float db2[8]{};

    const int total_hw = static_cast<int>(gridDim.x) * 8;
    const int global_hw = static_cast<int>(blockIdx.x) * 8 + hw;
    for (int r = global_hw; r < cfg.rows; r += total_hw) {
        const Sz off = static_cast<Sz>(r) * 384U;
        const auto* pre8 = reinterpret_cast<const uint4*>(v.pre + off);
        const auto* da8 = reinterpret_cast<const uint4*>(v.d_act + off);
        Bf16* dst = v.d_pre_out + off;

        const uint4 o0 = silu_bwd_u4_accum(__ldg(pre8 + hl), __ldg(da8 + hl), db0);
        const uint4 o1 = silu_bwd_u4_accum(__ldg(pre8 + hl + 16), __ldg(da8 + hl + 16), db1);
        const uint4 o2 = silu_bwd_u4_accum(__ldg(pre8 + hl + 32), __ldg(da8 + hl + 32), db2);
        ptx::st_global_v4_u32(dst + hl * 8, o0);
        ptx::st_global_v4_u32(dst + (hl + 16) * 8, o1);
        ptx::st_global_v4_u32(dst + (hl + 32) * 8, o2);
    }

    if (v.d_bias_f32_io != nullptr) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            s_db[hw][k][hl] = db0[k];
            s_db[hw][k][hl + 16] = db1[k];
            s_db[hw][k][hl + 32] = db2[k];
        }
        __syncthreads();
        if (tid < 96) {
            const int j0 = tid * 4;
            const int idx = j0 >> 3;
            const int k0 = j0 & 7;
            float t0 = 0.0F;
            float t1 = 0.0F;
            float t2 = 0.0F;
            float t3 = 0.0F;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                t0 += s_db[w][k0][idx];
                t1 += s_db[w][k0 + 1][idx];
                t2 += s_db[w][k0 + 2][idx];
                t3 += s_db[w][k0 + 3][idx];
            }
            ptx::red_global_add_v4_f32(v.d_bias_f32_io + j0, t0, t1, t2, t3);
        }
    }
}

__global__ void __launch_bounds__(128, 6) v72_silu_bias_bwd_gh200_kernel(
    SiluBiasBwdGh200Config cfg,
    SiluBiasBwdGh200Views v
) {
    const int cols8 = cfg.cols >> 3;
    const int c8 = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (c8 >= cols8) {
        return;
    }
    const Sz cs = static_cast<Sz>(cfg.cols);
    float db[8]{};
    for (int r = static_cast<int>(blockIdx.y); r < cfg.rows; r += static_cast<int>(gridDim.y)) {
        const Sz off = static_cast<Sz>(r) * cs;
        const uint4 pu = __ldg(reinterpret_cast<const uint4*>(v.pre + off) + c8);
        const uint4 du = __ldg(reinterpret_cast<const uint4*>(v.d_act + off) + c8);
        ptx::st_global_v4_u32(v.d_pre_out + off + c8 * 8, silu_bwd_u4_accum(pu, du, db));
    }
    if (v.d_bias_f32_io != nullptr) {
        ptx::red_global_add_v4_f32(v.d_bias_f32_io + c8 * 8, db[0], db[1], db[2], db[3]);
        ptx::red_global_add_v4_f32(v.d_bias_f32_io + c8 * 8 + 4, db[4], db[5], db[6], db[7]);
    }
}

bool try_launch_v72_silu_bias_bwd_gh200(
    const SiluBiasBwdGh200Config& cfg,
    const SiluBiasBwdGh200Views& v,
    cudaStream_t stream
) {
    if (cfg.rows <= 0 || cfg.cols <= 0) {
        return true;
    }
    if ((cfg.cols & 7) != 0 || v.pre == nullptr || v.d_act == nullptr || v.d_pre_out == nullptr ||
        !ptx::al16(v.pre) || !ptx::al16(v.d_act) || !ptx::al16(v.d_pre_out) ||
        !ptx::al16(v.d_bias_f32_io)) {
        return false;
    }
    const int sm = ptx::query_cur_sm_count();
    if (cfg.cols == 256) {
        const int need = (cfg.rows + 3) / 4;
        const int max_b = sm * 8;
        const unsigned int blocks = static_cast<unsigned int>((need < max_b) ? need : max_b);
        v72_silu_bias_bwd_gh200_w256_kernel<<<blocks, 128U, 0U, stream>>>(cfg, v);
        ptx::check_cuda(cudaGetLastError(), "v72_silu_bias_bwd_gh200_w256");
        return true;
    }
    if (cfg.cols == 384) {
        const int need = (cfg.rows + 7) / 8;
        const int max_b = sm * 5;
        const unsigned int blocks = static_cast<unsigned int>((need < max_b) ? need : max_b);
        v72_silu_bias_bwd_gh200_w384_kernel<<<blocks, 128U, 0U, stream>>>(cfg, v);
        ptx::check_cuda(cudaGetLastError(), "v72_silu_bias_bwd_gh200_w384");
        return true;
    }
    const int cols8 = cfg.cols >> 3;
    const unsigned int gx = static_cast<unsigned int>((cols8 + 127) / 128);
    const int max_gy = std::max(1, (sm * 6) / static_cast<int>(gx));
    const unsigned int gy = static_cast<unsigned int>((cfg.rows < max_gy) ? cfg.rows : max_gy);
    v72_silu_bias_bwd_gh200_kernel<<<dim3(gx, gy, 1U), 128U, 0U, stream>>>(cfg, v);
    ptx::check_cuda(cudaGetLastError(), "v72_silu_bias_bwd_gh200");
    return true;
}

}  // namespace hydra3::v72::gh200
