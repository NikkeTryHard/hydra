#include "v72_gh200_block_ops_attn_detail.cuh"
#include "v72_gh200_block_ops_launch.cuh"

namespace hydra3::v72::gh200 {

// 1B. Generic W<=512 Fused BlockAttnRes + RMSNorm Fwd Fallback (18m/21m)
template <int kNumSrc, int kSmemCols>
__global__ void __launch_bounds__(kArThreads, 6) v72_block_attnres_rmsnorm_fwd_gh200_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResRmsNormFwdGh200Views v
) {
    __shared__ const Bf16* s_src[kNumSrc];
    __shared__ uint4 s_x[kArWarps][kNumSrc][kSmemCols];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            s_src[s] = v.sources_bf16[s];
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * kArWarps + warp;
    if (row >= cfg.rows) {
        return;
    }

    const int vecs = cfg.width >> 3;
    const float inv_w = 1.0F / static_cast<float>(cfg.width);
    const Sz r_off = static_cast<Sz>(row) * static_cast<Sz>(cfg.width);
    const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(kNumSrc);

    uint4 qw[kGh200MaxChunks];
#pragma unroll
    for (int c = 0; c < kGh200MaxChunks; ++c) {
        const int idx = lane + c * 32;
        qw[c] = (idx < vecs) ? *reinterpret_cast<const uint4*>(v.query_bf16 + idx * 8) : uint4{};
    }

    float logits[kNumSrc];
#pragma unroll
    for (int s = 0; s < kNumSrc; ++s) {
        const Bf16* sp = s_src[s] + r_off;
        float ss = 0.0F;
        float dq = 0.0F;
#pragma unroll
        for (int c = 0; c < kGh200MaxChunks; ++c) {
            const int idx = lane + c * 32;
            if (idx < vecs) {
                const uint4 xv = *reinterpret_cast<const uint4*>(sp + idx * 8);
                s_x[warp][s][idx] = xv;
                ss += sum_sq_u4(xv);
                dq += dot_u4(xv, qw[c]);
            }
        }
        ss = warp_sum(ss);
        dq = warp_sum(dq);
        const float rstd = rsqrtf(ss * inv_w + cfg.eps);
        logits[s] = dq * rstd;
        if (lane == 0 && v.rstd_out != nullptr) {
            v.rstd_out[s_off + static_cast<Sz>(s)] = rstd;
        }
    }

    float mx = logits[0];
#pragma unroll
    for (int s = 1; s < kNumSrc; ++s) {
        mx = fmaxf(mx, logits[s]);
    }
    float alpha[kNumSrc];
    float sm = 0.0F;
#pragma unroll
    for (int s = 0; s < kNumSrc; ++s) {
        const float e = __expf(logits[s] - mx);
        alpha[s] = e;
        sm += e;
    }
    const float inv_sm = __frcp_rn(sm);
#pragma unroll
    for (int s = 0; s < kNumSrc; ++s) {
        alpha[s] *= inv_sm;
        if (lane == 0 && v.alpha_out != nullptr) {
            v.alpha_out[s_off + static_cast<Sz>(s)] = alpha[s];
        }
    }

    uint4 h_bf16[kGh200MaxChunks];
    float ss_h = 0.0F;
#pragma unroll
    for (int c = 0; c < kGh200MaxChunks; ++c) {
        const int idx = lane + c * 32;
        if (idx < vecs) {
            float o[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                const float a = alpha[s];
                const uint4 xv = s_x[warp][s][idx];
                const float2 f0 = u32_to_f2(xv.x);
                const float2 f1 = u32_to_f2(xv.y);
                const float2 f2 = u32_to_f2(xv.z);
                const float2 f3 = u32_to_f2(xv.w);
                o[0] = fmaf(a, f0.x, o[0]);
                o[1] = fmaf(a, f0.y, o[1]);
                o[2] = fmaf(a, f1.x, o[2]);
                o[3] = fmaf(a, f1.y, o[3]);
                o[4] = fmaf(a, f2.x, o[4]);
                o[5] = fmaf(a, f2.y, o[5]);
                o[6] = fmaf(a, f3.x, o[6]);
                o[7] = fmaf(a, f3.y, o[7]);
            }
            if (v.loop_emb_opt != nullptr) {
                const uint4 lv = *reinterpret_cast<const uint4*>(v.loop_emb_opt + idx * 8);
                auto add_l = [](U32 pre_u, U32 lu) -> U32 {
                    const float2 pf = u32_to_f2(pre_u);
                    const float2 lf = u32_to_f2(lu);
                    return f2_to_u32(pf.x + lf.x, pf.y + lf.y);
                };
                h_bf16[c] = make_uint4(
                    add_l(f2_to_u32(o[0], o[1]), lv.x),
                    add_l(f2_to_u32(o[2], o[3]), lv.y),
                    add_l(f2_to_u32(o[4], o[5]), lv.z),
                    add_l(f2_to_u32(o[6], o[7]), lv.w)
                );
            } else {
                h_bf16[c] = make_uint4(
                    f2_to_u32(o[0], o[1]),
                    f2_to_u32(o[2], o[3]),
                    f2_to_u32(o[4], o[5]),
                    f2_to_u32(o[6], o[7])
                );
            }
            if (v.ar_out_opt != nullptr) {
                *reinterpret_cast<uint4*>(v.ar_out_opt + r_off + idx * 8) = h_bf16[c];
            }
            ss_h += sum_sq_u4(h_bf16[c]);
        } else {
            h_bf16[c] = uint4{};
        }
    }

    ss_h = warp_sum(ss_h);
    const float ln_rstd = rsqrtf(ss_h * inv_w + cfg.eps);
    if (lane == 0 && v.ln_rstd_out != nullptr) {
        v.ln_rstd_out[row] = ln_rstd;
    }

    Bf16* ln_dst = v.ln_out_bf16 + r_off;
#pragma unroll
    for (int c = 0; c < kGh200MaxChunks; ++c) {
        const int idx = lane + c * 32;
        if (idx < vecs) {
            const uint4 gm = *reinterpret_cast<const uint4*>(v.rms_gamma_bf16 + idx * 8);
            *reinterpret_cast<uint4*>(ln_dst + idx * 8) = make_uint4(
                rms_scale_pair(h_bf16[c].x, gm.x, ln_rstd),
                rms_scale_pair(h_bf16[c].y, gm.y, ln_rstd),
                rms_scale_pair(h_bf16[c].z, gm.z, ln_rstd),
                rms_scale_pair(h_bf16[c].w, gm.w, ln_rstd)
            );
        }
    }
}

namespace block_ops_launch_detail {

bool launch_fwd_generic(
    int num_sources,
    bool w384,
    unsigned int blocks,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormFwdGh200Views& v,
    cudaStream_t stream
) {
    switch (num_sources) {
        case 1:
            if (w384)
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<1, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            else
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<1, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            return true;
        case 2:
            if (w384)
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<2, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            else
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<2, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            return true;
        case 3:
            if (w384)
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<3, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            else
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<3, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            return true;
        case 4:
            if (w384)
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<4, 48>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            else
                v72_block_attnres_rmsnorm_fwd_gh200_kernel<4, 64>
                    <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
            return true;
        default:
            return false;
    }
}

}  // namespace block_ops_launch_detail

}  // namespace hydra3::v72::gh200
