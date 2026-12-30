#include "v72_gh200_block_ops_attn_detail.cuh"
#include "v72_gh200_block_ops_launch.cuh"

namespace hydra3::v72::gh200 {

// 2A-256. Full-Warp Zero-SMEM-x W=256 BlockAttnRes BF16 Backward (GH200)
//         32 lanes x 1 uint4 = 256 exact (0 dead lanes, 4 KiB epilogue-only SMEM,
//         parallel upfront LDG.128.CG.L2::256B, streaming .cs stores on s<ns-1, STACK: 0!)
template <int kNumSrc>
__global__ void
__launch_bounds__(kArThreads, ar_bwd_bf16_w256_bounds_occ<kNumSrc>()) v72_block_attnres_bwd_bf16_gh200_w256_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResV72BwdBf16Views v,
    BlockAttnResBwdGh200Opts opts
) {
    __shared__ float4 s_red[kArWarps][2][32];  // 4 KiB epilogue-only, 0 bank conflicts

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    Float8 dq{};
    constexpr float kInv256 = 1.0F / 256.0F;
    const int total_warps = static_cast<int>(gridDim.x) * kArWarps;
    const int global_warp = static_cast<int>(blockIdx.x) * kArWarps + warp;
    const auto* qp = reinterpret_cast<const uint4*>(v.query_bf16);

#pragma unroll 1
    for (int row = global_warp; row < cfg.rows; row += total_warps) {
        asm volatile("" : "+r"(row));
        const Sz r_off = static_cast<Sz>(row) * 256U;
        const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(kNumSrc);

        uint4 x[kNumSrc];
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const auto* sp = reinterpret_cast<const uint4*>(pick_src_bwd<kNumSrc>(v, s) + r_off);
            x[s] = ld_global_cg_l2_256b_v4_u32(sp + lane);
        }
        const uint4 dh =
            ld_global_cs_v4_u32(reinterpret_cast<const uint4*>(v.d_out_bf16 + r_off) + lane);

        uint4 cur_s[kNumSrc]{};
        if (!opts.overwrite_all) {
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                const bool use_skip = (s == kNumSrc - 1) && (opts.last_skip_src_opt != nullptr);
                if (use_skip) {
                    cur_s[s] = ld_global_cs_v4_u32(
                        reinterpret_cast<const uint4*>(opts.last_skip_src_opt + r_off) + lane
                    );
                } else {
                    cur_s[s] = ld_global_cg_l2_256b_v4_u32(
                        reinterpret_cast<const uint4*>(pick_dsrc_bwd<kNumSrc>(v, s) + r_off) + lane
                    );
                }
            }
        }

        const uint4 qv = __ldg(qp + lane);
        float da_part[kNumSrc];
        float qd_part[kNumSrc];
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            da_part[s] = dot_u4(dh, x[s]);
            qd_part[s] = dot_u4(qv, x[s]);
        }

        float a_v[kNumSrc];
        float dalpha[kNumSrc];
        float qdot[kNumSrc];
        float m = 0.0F;
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            a_v[s] = __ldg(v.alpha + s_off + static_cast<Sz>(s));
            dalpha[s] = warp_sum_uniform(da_part[s]);
            qdot[s] = warp_sum_uniform(qd_part[s]);
            m = fmaf(a_v[s], dalpha[s], m);
        }

#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const float r = __ldg(v.rstd + s_off + static_cast<Sz>(s));
            const float dz_r = a_v[s] * (dalpha[s] - m) * r;
            const float cs = dz_r * r * r * qdot[s] * kInv256;
            const uint4 cur = opts.overwrite_all ? uint4{} : cur_s[s];
            const U32 u0 =
                attnres_bwd_pair(x[s].x, dh.x, qv.x, cur.x, a_v[s], dz_r, cs, dq.v0, dq.v1);
            const U32 u1 =
                attnres_bwd_pair(x[s].y, dh.y, qv.y, cur.y, a_v[s], dz_r, cs, dq.v2, dq.v3);
            const U32 u2 =
                attnres_bwd_pair(x[s].z, dh.z, qv.z, cur.z, a_v[s], dz_r, cs, dq.v4, dq.v5);
            const U32 u3 =
                attnres_bwd_pair(x[s].w, dh.w, qv.w, cur.w, a_v[s], dz_r, cs, dq.v6, dq.v7);
            Bf16* dst = pick_dsrc_bwd<kNumSrc>(v, s) + r_off + static_cast<Sz>(lane) * 8U;
            const uint4 out_v = make_uint4(u0, u1, u2, u3);
            if (s + 1 < kNumSrc) {
                st_global_cs_v4_u32(dst, out_v);
            } else {
                ptx::st_global_v4_u32(dst, out_v);
            }
        }
    }

    if (v.d_query_f32_io != nullptr) {
        s_red[warp][0][lane] = make_float4(dq.v0, dq.v1, dq.v2, dq.v3);
        s_red[warp][1][lane] = make_float4(dq.v4, dq.v5, dq.v6, dq.v7);
        __syncthreads();
        flush_warp_sred8_v4(s_red, tid, v.d_query_f32_io);
    }
}

// 2A. Exact Half-Warp W=384 BlockAttnRes BF16 Backward (GH200)
//     16 lanes x 3 uint4s = 384 exact -> 0 dead lanes, SMEM-cached s_q[48],
//     8 rows/CTA, fire-and-forget red.global.v4.f32 epilogue, STACK: 0!
template <int kNumSrc>
__global__ void __launch_bounds__(kArThreads, 5) v72_block_attnres_bwd_bf16_gh200_w384_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResV72BwdBf16Views v,
    BlockAttnResBwdGh200Opts opts
) {
    __shared__ const Bf16* s_src[kNumSrc];
    __shared__ Bf16* s_dsrc[kNumSrc];
    __shared__ uint4 s_q[48];
    __shared__ float s_dalpha[kArHalfWarps][kNumSrc];
    __shared__ float s_qdot[kArHalfWarps][kNumSrc];
    __shared__ uint4 s_x[kArHalfWarps][kNumSrc][48];  // 6..24 KB
    __shared__ float s_dq[kArHalfWarps][8][50];  // 12.8 KB, 0 bank conflicts (400%32==16)

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < kNumSrc) {
        s_src[tid] = v.sources_bf16[tid];
        s_dsrc[tid] = v.d_sources_bf16_io[tid];
    }
    if (tid < 48) {
        s_q[tid] = reinterpret_cast<const uint4*>(v.query_bf16)[tid];
    }
    const int hw = tid >> 4;
    const int hl = tid & 15;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        s_dq[hw][k][hl] = 0.0F;
        s_dq[hw][k][hl + 16] = 0.0F;
        s_dq[hw][k][hl + 32] = 0.0F;
    }
    __syncthreads();

    constexpr float kInv384 = 1.0F / 384.0F;
    const int total_hw = static_cast<int>(gridDim.x) * kArHalfWarps;
    const int global_hw = static_cast<int>(blockIdx.x) * kArHalfWarps + hw;

    for (int row = global_hw; row < cfg.rows; row += total_hw) {
        const Sz r_off = static_cast<Sz>(row) * 384U;
        const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(kNumSrc);
        const auto* dhp = reinterpret_cast<const uint4*>(v.d_out_bf16 + r_off);

        const uint4 dh0 = dhp[hl];
        const uint4 dh1 = dhp[hl + 16];
        const uint4 dh2 = dhp[hl + 32];

#pragma unroll 1
        for (int s = 0; s < kNumSrc; ++s) {
            const auto* sp = reinterpret_cast<const uint4*>(s_src[s] + r_off);
            const uint4 x0 = sp[hl];
            const uint4 x1 = sp[hl + 16];
            const uint4 x2 = sp[hl + 32];
            if (s + 1 < kNumSrc) {
                const auto* sp_n = reinterpret_cast<const uint4*>(s_src[s + 1] + r_off);
                ptx::prefetch_global_l1(sp_n + hl);
                ptx::prefetch_global_l1(sp_n + hl + 16);
                ptx::prefetch_global_l1(sp_n + hl + 32);
            }
            s_x[hw][s][hl] = x0;
            s_x[hw][s][hl + 16] = x1;
            s_x[hw][s][hl + 32] = x2;
            const float da = half_warp_sum(dot_u4(dh0, x0) + dot_u4(dh1, x1) + dot_u4(dh2, x2));
            const float qd = half_warp_sum(
                dot_u4(s_q[hl], x0) + dot_u4(s_q[hl + 16], x1) + dot_u4(s_q[hl + 32], x2)
            );
            if (hl == 0) {
                s_dalpha[hw][s] = da;
                s_qdot[hw][s] = qd;
            }
        }
        const U32 hw_mask = ((threadIdx.x & 16U) == 0U) ? 0x0000FFFFU : 0xFFFF0000U;
        __syncwarp(hw_mask);

        float m = 0.0F;
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            m = fmaf(__ldg(v.alpha + s_off + static_cast<Sz>(s)), s_dalpha[hw][s], m);
        }

#pragma unroll 1
        for (int s = 0; s < kNumSrc; ++s) {
            const float a = __ldg(v.alpha + s_off + static_cast<Sz>(s));
            const float r = __ldg(v.rstd + s_off + static_cast<Sz>(s));
            const float dz_r = a * (s_dalpha[hw][s] - m) * r;
            const float cs = dz_r * r * r * s_qdot[hw][s] * kInv384;
            Bf16* dvp = s_dsrc[s] + r_off;
            const bool use_skip =
                (!opts.overwrite_all && (s == kNumSrc - 1) && opts.last_skip_src_opt != nullptr);
            const Bf16* cur_base = use_skip ? (opts.last_skip_src_opt + r_off) : dvp;

            {
                const int idx = hl;
                const int col = idx * 8;
                const uint4 cur =
                    opts.overwrite_all ? uint4{} : *reinterpret_cast<const uint4*>(cur_base + col);
                ptx::st_global_v4_u32(
                    dvp + col,
                    attnres_bwd_u4_smem(
                        s_x[hw][s][idx],
                        dh0,
                        s_q[idx],
                        cur,
                        a,
                        dz_r,
                        cs,
                        s_dq,
                        hw,
                        idx
                    )
                );
            }
            {
                const int idx = hl + 16;
                const int col = idx * 8;
                const uint4 cur =
                    opts.overwrite_all ? uint4{} : *reinterpret_cast<const uint4*>(cur_base + col);
                ptx::st_global_v4_u32(
                    dvp + col,
                    attnres_bwd_u4_smem(
                        s_x[hw][s][idx],
                        dh1,
                        s_q[idx],
                        cur,
                        a,
                        dz_r,
                        cs,
                        s_dq,
                        hw,
                        idx
                    )
                );
            }
            {
                const int idx = hl + 32;
                const int col = idx * 8;
                const uint4 cur =
                    opts.overwrite_all ? uint4{} : *reinterpret_cast<const uint4*>(cur_base + col);
                ptx::st_global_v4_u32(
                    dvp + col,
                    attnres_bwd_u4_smem(
                        s_x[hw][s][idx],
                        dh2,
                        s_q[idx],
                        cur,
                        a,
                        dz_r,
                        cs,
                        s_dq,
                        hw,
                        idx
                    )
                );
            }
        }
    }

    if (v.d_query_f32_io != nullptr) {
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
                t0 += s_dq[w][k0][idx];
                t1 += s_dq[w][k0 + 1][idx];
                t2 += s_dq[w][k0 + 2][idx];
                t3 += s_dq[w][k0 + 3][idx];
            }
            ptx::red_global_add_v4_f32(v.d_query_f32_io + j0, t0, t1, t2, t3);
        }
    }
}

namespace block_ops_launch_detail {

bool launch_bwd_bf16_w256(
    int num_sources,
    unsigned int blocks,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72BwdBf16Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
) {
    switch (num_sources) {
        case 1:
            v72_block_attnres_bwd_bf16_gh200_w256_kernel<1>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            return true;
        case 2:
            v72_block_attnres_bwd_bf16_gh200_w256_kernel<2>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            return true;
        case 3:
            v72_block_attnres_bwd_bf16_gh200_w256_kernel<3>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            return true;
        case 4:
            v72_block_attnres_bwd_bf16_gh200_w256_kernel<4>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            return true;
        default:
            return false;
    }
}

bool launch_bwd_bf16_w384(
    int num_sources,
    unsigned int blocks,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72BwdBf16Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
) {
    switch (num_sources) {
        case 1:
            v72_block_attnres_bwd_bf16_gh200_w384_kernel<1>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            return true;
        case 2:
            v72_block_attnres_bwd_bf16_gh200_w384_kernel<2>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            return true;
        case 3:
            v72_block_attnres_bwd_bf16_gh200_w384_kernel<3>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            return true;
        case 4:
            v72_block_attnres_bwd_bf16_gh200_w384_kernel<4>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            return true;
        default:
            return false;
    }
}

}  // namespace block_ops_launch_detail

}  // namespace hydra3::v72::gh200
