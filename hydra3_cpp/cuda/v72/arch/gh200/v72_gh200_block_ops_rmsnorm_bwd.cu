#include "v72_gh200_block_ops_attn_detail.cuh"
#include "v72_gh200_block_ops_launch.cuh"

namespace hydra3::v72::gh200 {

// 3A-256. Full-Warp Register-Accumulating W=256 Persistent RMSNorm Backward (GH200)
//         32 lanes x 1 uint4 = 256 exact -> 0 dead lanes, gamma + dg[8] in registers (0 SMEM
//         ops in loop!), normal L1/L2 coalesced loads + next-row L1 prefetch, 64-reg cap
//         (32 warps/SM, cross-iter ILP), 4 KiB epilogue-only SMEM, red.global.v4.f32, STACK: 0!
__global__ void __launch_bounds__(
    kArThreads,
    rmsnorm_bwd_w256_bounds_occ()
) v72_rmsnorm_bwd_gh200_w256_kernel(RmsNormV72Config cfg, RmsNormV72BwdViews v) {
    __shared__ float4 s_red[kArWarps][2][32];  // 4 KiB epilogue-only, 0 bank conflicts

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4 g = __ldg(reinterpret_cast<const uint4*>(v.gamma) + lane);
    Float8 dg{};
    constexpr float kInv256 = 1.0F / 256.0F;
    const int total_warps = static_cast<int>(gridDim.x) * kArWarps;
    const int global_warp = static_cast<int>(blockIdx.x) * kArWarps + warp;

    for (int row = global_warp; row < cfg.rows; row += total_warps) {
        const Sz off = static_cast<Sz>(row) * 256U;
        const uint4 dy = reinterpret_cast<const uint4*>(v.d_y + off)[lane];
        const uint4 x = __ldg(reinterpret_cast<const uint4*>(v.x_in + off) + lane);
        const float rstd = __ldg(v.rstd + row);

        if (row + total_warps < cfg.rows) {
            const Sz noff = static_cast<Sz>(row + total_warps) * 256U;
            ptx::prefetch_global_l1(reinterpret_cast<const uint4*>(v.d_y + noff) + lane);
            ptx::prefetch_global_l1(reinterpret_cast<const uint4*>(v.x_in + noff) + lane);
        }

        const float dot = u4_rms_bwd_dot(dy, x, g);
        const float coeff = warp_sum_uniform(dot) * (rstd * rstd * rstd) * kInv256;

        const U32 u0 = rms_bwd_out_pair(dy.x, x.x, g.x, rstd, coeff, dg.v0, dg.v1);
        const U32 u1 = rms_bwd_out_pair(dy.y, x.y, g.y, rstd, coeff, dg.v2, dg.v3);
        const U32 u2 = rms_bwd_out_pair(dy.z, x.z, g.z, rstd, coeff, dg.v4, dg.v5);
        const U32 u3 = rms_bwd_out_pair(dy.w, x.w, g.w, rstd, coeff, dg.v6, dg.v7);
        ptx::st_global_v4_u32(
            v.d_x_out + off + static_cast<Sz>(lane) * 8U,
            make_uint4(u0, u1, u2, u3)
        );
    }

    if (v.d_gamma_f32_acc != nullptr) {
        s_red[warp][0][lane] = make_float4(dg.v0, dg.v1, dg.v2, dg.v3);
        s_red[warp][1][lane] = make_float4(dg.v4, dg.v5, dg.v6, dg.v7);
        __syncthreads();
        flush_warp_sred8_v4(s_red, tid, v.d_gamma_f32_acc);
    }
}

// 3A. Exact Half-Warp W=384 Persistent RMSNorm Backward (GH200)
//     16 lanes x 3 uint4s = 384 exact -> 0 dead lanes, SMEM s_g[48], red.v4 epilogue!
__global__ void __launch_bounds__(kArThreads, 5) v72_rmsnorm_bwd_gh200_w384_kernel(
    RmsNormV72Config cfg,
    RmsNormV72BwdViews v
) {
    __shared__ uint4 s_g[48];
    __shared__ float s_red[kArHalfWarps][8][50];  // 12.8 KB, 0 bank conflicts (400%32==16)

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 48) {
        s_g[tid] = reinterpret_cast<const uint4*>(v.gamma)[tid];
    }
    const int hw = tid >> 4;
    const int hl = tid & 15;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        s_red[hw][k][hl] = 0.0F;
        s_red[hw][k][hl + 16] = 0.0F;
        s_red[hw][k][hl + 32] = 0.0F;
    }
    __syncthreads();

    constexpr float kInv384 = 1.0F / 384.0F;
    const int total_hw = static_cast<int>(gridDim.x) * kArHalfWarps;
    const int global_hw = static_cast<int>(blockIdx.x) * kArHalfWarps + hw;

    for (int row = global_hw; row < cfg.rows; row += total_hw) {
        const Sz off = static_cast<Sz>(row) * 384U;
        const auto* dy8 = reinterpret_cast<const uint4*>(v.d_y + off);
        const auto* x8 = reinterpret_cast<const uint4*>(v.x_in + off);
        Bf16* dx_base = v.d_x_out + off;
        const float rstd = v.rstd[row];

        const uint4 dy0 = dy8[hl];
        const uint4 x0 = x8[hl];
        const uint4 dy1 = dy8[hl + 16];
        const uint4 x1 = x8[hl + 16];
        const uint4 dy2 = dy8[hl + 32];
        const uint4 x2 = x8[hl + 32];
        if (row + total_hw < cfg.rows) {
            const Sz noff = static_cast<Sz>(row + total_hw) * 384U;
            const auto* ndy = reinterpret_cast<const uint4*>(v.d_y + noff);
            const auto* nx = reinterpret_cast<const uint4*>(v.x_in + noff);
            ptx::prefetch_global_l1(ndy + hl);
            ptx::prefetch_global_l1(nx + hl);
            ptx::prefetch_global_l1(ndy + hl + 16);
            ptx::prefetch_global_l1(nx + hl + 16);
            ptx::prefetch_global_l1(ndy + hl + 32);
            ptx::prefetch_global_l1(nx + hl + 32);
        }

        float dot = 0.0F;
        {
            const uint4 gv = s_g[hl];
            dot += rms_bwd_dot_pair(dy0.x, x0.x, gv.x) + rms_bwd_dot_pair(dy0.y, x0.y, gv.y) +
                rms_bwd_dot_pair(dy0.z, x0.z, gv.z) + rms_bwd_dot_pair(dy0.w, x0.w, gv.w);
        }
        {
            const uint4 gv = s_g[hl + 16];
            dot += rms_bwd_dot_pair(dy1.x, x1.x, gv.x) + rms_bwd_dot_pair(dy1.y, x1.y, gv.y) +
                rms_bwd_dot_pair(dy1.z, x1.z, gv.z) + rms_bwd_dot_pair(dy1.w, x1.w, gv.w);
        }
        {
            const uint4 gv = s_g[hl + 32];
            dot += rms_bwd_dot_pair(dy2.x, x2.x, gv.x) + rms_bwd_dot_pair(dy2.y, x2.y, gv.y) +
                rms_bwd_dot_pair(dy2.z, x2.z, gv.z) + rms_bwd_dot_pair(dy2.w, x2.w, gv.w);
        }
        const float coeff = half_warp_sum(dot) * (rstd * rstd * rstd) * kInv384;

        ptx::st_global_v4_u32(
            dx_base + hl * 8,
            rms_bwd_out_u4_smem(dy0, x0, s_g[hl], rstd, coeff, s_red, hw, hl)
        );
        ptx::st_global_v4_u32(
            dx_base + (hl + 16) * 8,
            rms_bwd_out_u4_smem(dy1, x1, s_g[hl + 16], rstd, coeff, s_red, hw, hl + 16)
        );
        ptx::st_global_v4_u32(
            dx_base + (hl + 32) * 8,
            rms_bwd_out_u4_smem(dy2, x2, s_g[hl + 32], rstd, coeff, s_red, hw, hl + 32)
        );
    }

    if (v.d_gamma_f32_acc != nullptr) {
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
            for (int w = 0; w < kArHalfWarps; ++w) {
                t0 += s_red[w][k0][idx];
                t1 += s_red[w][k0 + 1][idx];
                t2 += s_red[w][k0 + 2][idx];
                t3 += s_red[w][k0 + 3][idx];
            }
            ptx::red_global_add_v4_f32(v.d_gamma_f32_acc + j0, t0, t1, t2, t3);
        }
    }
}

// 3B. Generic W<=512 Persistent RMSNorm Backward Fallback (18m/21m)
__global__ void __launch_bounds__(kArThreads, 7) v72_rmsnorm_bwd_gh200_kernel(
    RmsNormV72Config cfg,
    RmsNormV72BwdViews v
) {
    __shared__ float s_red[kArWarps][8][64];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vecs = cfg.width >> 3;
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const int total_warps = static_cast<int>(gridDim.x) * kArWarps;
    const int global_warp = static_cast<int>(blockIdx.x) * kArWarps + warp;

    float dg_acc[kGh200MaxChunks][8]{};

    for (int row = global_warp; row < cfg.rows; row += total_warps) {
        const Sz off = static_cast<Sz>(row) * static_cast<Sz>(cfg.width);
        const auto* dy8 = reinterpret_cast<const uint4*>(v.d_y + off);
        const auto* x8 = reinterpret_cast<const uint4*>(v.x_in + off);
        auto* dx8 = reinterpret_cast<uint4*>(v.d_x_out + off);
        const float rstd = v.rstd[row];

        uint4 dy_reg[kGh200MaxChunks];
        uint4 x_reg[kGh200MaxChunks];
        float dot = 0.0F;
#pragma unroll
        for (int c = 0; c < kGh200MaxChunks; ++c) {
            const int idx = lane + c * 32;
            if (idx < vecs) {
                dy_reg[c] = dy8[idx];
                x_reg[c] = x8[idx];
                const uint4 gv = __ldg(reinterpret_cast<const uint4*>(v.gamma + idx * 8));
                dot += rms_bwd_dot_pair(dy_reg[c].x, x_reg[c].x, gv.x);
                dot += rms_bwd_dot_pair(dy_reg[c].y, x_reg[c].y, gv.y);
                dot += rms_bwd_dot_pair(dy_reg[c].z, x_reg[c].z, gv.z);
                dot += rms_bwd_dot_pair(dy_reg[c].w, x_reg[c].w, gv.w);
            } else {
                dy_reg[c] = uint4{};
                x_reg[c] = uint4{};
            }
        }
        dot = warp_sum(dot);
        const float coeff = dot * (rstd * rstd * rstd) * inv_w;

#pragma unroll
        for (int c = 0; c < kGh200MaxChunks; ++c) {
            const int idx = lane + c * 32;
            if (idx < vecs) {
                const uint4 gv = __ldg(reinterpret_cast<const uint4*>(v.gamma + idx * 8));
                dx8[idx] = make_uint4(
                    rms_bwd_out_pair(
                        dy_reg[c].x,
                        x_reg[c].x,
                        gv.x,
                        rstd,
                        coeff,
                        dg_acc[c][0],
                        dg_acc[c][1]
                    ),
                    rms_bwd_out_pair(
                        dy_reg[c].y,
                        x_reg[c].y,
                        gv.y,
                        rstd,
                        coeff,
                        dg_acc[c][2],
                        dg_acc[c][3]
                    ),
                    rms_bwd_out_pair(
                        dy_reg[c].z,
                        x_reg[c].z,
                        gv.z,
                        rstd,
                        coeff,
                        dg_acc[c][4],
                        dg_acc[c][5]
                    ),
                    rms_bwd_out_pair(
                        dy_reg[c].w,
                        x_reg[c].w,
                        gv.w,
                        rstd,
                        coeff,
                        dg_acc[c][6],
                        dg_acc[c][7]
                    )
                );
            }
        }
    }

    if (v.d_gamma_f32_acc != nullptr) {
#pragma unroll
        for (int c = 0; c < kGh200MaxChunks; ++c) {
            const int idx = lane + c * 32;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_red[warp][k][idx] = dg_acc[c][k];
            }
        }
        __syncthreads();
        for (int j = tid; j < cfg.width; j += kArThreads) {
            const int idx = j >> 3;
            const int k = j & 7;
            const float tot =
                s_red[0][k][idx] + s_red[1][k][idx] + s_red[2][k][idx] + s_red[3][k][idx];
            atomicAdd(v.d_gamma_f32_acc + j, tot);
        }
    }
}

// 6. Vectorized 128-bit Hopper FP32 -> BF16 Cast (16 floats -> 2x st.global.v4.u32)
__global__ void __launch_bounds__(
    256,
    4
) v72_f32_to_bf16_gh200_kernel(const float* __restrict__ src, Bf16* __restrict__ dst, Sz numel) {
    const Sz n16 = numel >> 4U;
    const Sz stride = static_cast<Sz>(gridDim.x) * 256U;
    for (Sz g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x); g < n16;
         g += stride) {
        const Sz base = g << 4U;
        const float4 f0 = __ldg(reinterpret_cast<const float4*>(src + base));
        const float4 f1 = __ldg(reinterpret_cast<const float4*>(src + base + 4U));
        const float4 f2 = __ldg(reinterpret_cast<const float4*>(src + base + 8U));
        const float4 f3 = __ldg(reinterpret_cast<const float4*>(src + base + 12U));
        ptx::st_global_v4_u32(
            dst + base,
            make_uint4(
                f2_to_u32(f0.x, f0.y),
                f2_to_u32(f0.z, f0.w),
                f2_to_u32(f1.x, f1.y),
                f2_to_u32(f1.z, f1.w)
            )
        );
        ptx::st_global_v4_u32(
            dst + base + 8U,
            make_uint4(
                f2_to_u32(f2.x, f2.y),
                f2_to_u32(f2.z, f2.w),
                f2_to_u32(f3.x, f3.y),
                f2_to_u32(f3.z, f3.w)
            )
        );
    }
    const Sz tail_start = n16 << 4U;
    const Sz tid_g = static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x);
    if (tail_start + tid_g < numel) {
        dst[tail_start + tid_g] = __float2bfloat16(src[tail_start + tid_g]);
    }
}
}  // namespace hydra3::v72::gh200
