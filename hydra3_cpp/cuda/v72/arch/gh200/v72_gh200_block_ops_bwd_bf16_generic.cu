#include "v72_gh200_block_ops_attn_detail.cuh"
#include "v72_gh200_block_ops_launch.cuh"

namespace hydra3::v72::gh200 {

// 2B. Generic W<=512 BlockAttnRes BF16 Backward Fallback (18m/21m)
template <int kNumSrc, int kSmemCols>
__global__ void __launch_bounds__(kArThreads, 6) v72_block_attnres_bwd_bf16_gh200_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResV72BwdBf16Views v,
    BlockAttnResBwdGh200Opts opts
) {
    __shared__ const Bf16* s_src[kNumSrc];
    __shared__ Bf16* s_dsrc[kNumSrc];

    union BwdSmem {
        uint4 s_x[kArWarps][kNumSrc][kSmemCols];
        float s_red[kArWarps][8][kSmemCols];
    };

    __shared__ BwdSmem smem;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            s_src[s] = v.sources_bf16[s];
            s_dsrc[s] = v.d_sources_bf16_io[s];
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vecs = cfg.width >> 3;
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const int total_warps = static_cast<int>(gridDim.x) * kArWarps;
    const int global_warp = static_cast<int>(blockIdx.x) * kArWarps + warp;

    float dq_acc[kGh200MaxChunks][8]{};

    for (int row = global_warp; row < cfg.rows; row += total_warps) {
        const Sz r_off = static_cast<Sz>(row) * static_cast<Sz>(cfg.width);
        const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(kNumSrc);
        const Bf16* dhp = v.d_out_bf16 + r_off;

        uint4 dh_reg[kGh200MaxChunks];
#pragma unroll
        for (int c = 0; c < kGh200MaxChunks; ++c) {
            const int idx = lane + c * 32;
            dh_reg[c] = (idx < vecs) ? *reinterpret_cast<const uint4*>(dhp + idx * 8) : uint4{};
        }

        float dalpha[kNumSrc];
        float qdot[kNumSrc];
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const Bf16* sp = s_src[s] + r_off;
            float da = 0.0F;
            float qd = 0.0F;
#pragma unroll
            for (int c = 0; c < kGh200MaxChunks; ++c) {
                const int idx = lane + c * 32;
                if (idx < vecs) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(sp + idx * 8);
                    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(v.query_bf16 + idx * 8));
                    smem.s_x[warp][s][idx] = xv;
                    da += dot_u4(dh_reg[c], xv);
                    qd += dot_u4(qv, xv);
                }
            }
            dalpha[s] = warp_sum(da);
            qdot[s] = warp_sum(qd);
        }

        float m = 0.0F;
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            m = fmaf(__ldg(v.alpha + s_off + static_cast<Sz>(s)), dalpha[s], m);
        }

#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const float a = __ldg(v.alpha + s_off + static_cast<Sz>(s));
            const float r = __ldg(v.rstd + s_off + static_cast<Sz>(s));
            const float dz_r = a * (dalpha[s] - m) * r;
            const float cs = dz_r * r * r * qdot[s] * inv_w;
            Bf16* dvp = s_dsrc[s] + r_off;
            const bool use_skip =
                (!opts.overwrite_all && (s == kNumSrc - 1) && opts.last_skip_src_opt != nullptr);
            const Bf16* cur_base = use_skip ? (opts.last_skip_src_opt + r_off) : dvp;
#pragma unroll
            for (int c = 0; c < kGh200MaxChunks; ++c) {
                const int idx = lane + c * 32;
                if (idx < vecs) {
                    const int col = idx * 8;
                    const uint4 xv = smem.s_x[warp][s][idx];
                    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(v.query_bf16 + col));
                    const uint4 cur = opts.overwrite_all
                        ? uint4{}
                        : *reinterpret_cast<const uint4*>(cur_base + col);
                    *reinterpret_cast<uint4*>(dvp + col) = make_uint4(
                        attnres_bwd_pair(
                            xv.x,
                            dh_reg[c].x,
                            qv.x,
                            cur.x,
                            a,
                            dz_r,
                            cs,
                            dq_acc[c][0],
                            dq_acc[c][1]
                        ),
                        attnres_bwd_pair(
                            xv.y,
                            dh_reg[c].y,
                            qv.y,
                            cur.y,
                            a,
                            dz_r,
                            cs,
                            dq_acc[c][2],
                            dq_acc[c][3]
                        ),
                        attnres_bwd_pair(
                            xv.z,
                            dh_reg[c].z,
                            qv.z,
                            cur.z,
                            a,
                            dz_r,
                            cs,
                            dq_acc[c][4],
                            dq_acc[c][5]
                        ),
                        attnres_bwd_pair(
                            xv.w,
                            dh_reg[c].w,
                            qv.w,
                            cur.w,
                            a,
                            dz_r,
                            cs,
                            dq_acc[c][6],
                            dq_acc[c][7]
                        )
                    );
                }
            }
        }
    }

    if (v.d_query_f32_io != nullptr) {
        __syncthreads();
#pragma unroll
        for (int c = 0; c < kGh200MaxChunks; ++c) {
            const int idx = lane + c * 32;
            if (idx < kSmemCols) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    smem.s_red[warp][k][idx] = dq_acc[c][k];
                }
            }
        }
        __syncthreads();
        for (int j = tid; j < cfg.width; j += kArThreads) {
            const int idx = j >> 3;
            const int k = j & 7;
            const float tot = smem.s_red[0][k][idx] + smem.s_red[1][k][idx] +
                smem.s_red[2][k][idx] + smem.s_red[3][k][idx];
            atomicAdd(v.d_query_f32_io + j, tot);
        }
    }
}

namespace block_ops_launch_detail {

bool launch_bwd_bf16_generic(
    int num_sources,
    bool w384,
    unsigned int blocks,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72BwdBf16Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
) {
    switch (num_sources) {
        case 1:
            if (w384)
                v72_block_attnres_bwd_bf16_gh200_kernel<1, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            else
                v72_block_attnres_bwd_bf16_gh200_kernel<1, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            return true;
        case 2:
            if (w384)
                v72_block_attnres_bwd_bf16_gh200_kernel<2, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            else
                v72_block_attnres_bwd_bf16_gh200_kernel<2, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            return true;
        case 3:
            if (w384)
                v72_block_attnres_bwd_bf16_gh200_kernel<3, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            else
                v72_block_attnres_bwd_bf16_gh200_kernel<3, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            return true;
        case 4:
            if (w384)
                v72_block_attnres_bwd_bf16_gh200_kernel<4, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            else
                v72_block_attnres_bwd_bf16_gh200_kernel<4, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
            return true;
        default:
            return false;
    }
}

}  // namespace block_ops_launch_detail

}  // namespace hydra3::v72::gh200
