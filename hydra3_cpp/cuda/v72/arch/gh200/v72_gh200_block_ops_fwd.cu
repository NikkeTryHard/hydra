#include "v72_gh200_block_ops_attn_detail.cuh"
#include "v72_gh200_block_ops_launch.cuh"

namespace hydra3::v72::gh200 {

// 1A-256. Half-Warp Pure-128b Zero-SMEM W=256 BlockAttnRes + RMSNorm Fwd (GH200)
//         16 lanes x 2 uint4 = 256 exact (0 dead lanes, 0 B SMEM, 0 barriers, STACK: 0!)
template <int kNumSrc, bool kHasExtras>
__global__ void
__launch_bounds__(kArThreads, fwd_w256_bounds_occ<kNumSrc>()) v72_block_attnres_rmsnorm_fwd_gh200_w256_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResRmsNormFwdGh200Views v
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;  // 0..7 (1 half-warp per row)
    const int hl = tid & 15;  // 0..15 (16 lanes x 2 uint4 = 256 exact)
    const int row = static_cast<int>(blockIdx.x) * kArHalfWarps + hw;
    if (row >= cfg.rows) {
        return;
    }

    constexpr float kInv256 = 1.0F / 256.0F;
    const Sz r_off = static_cast<Sz>(row) * 256U;
    const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(kNumSrc);

    Float8 o0{};
    Float8 o1{};
    float ln_rstd = 0.0F;

    if constexpr (kNumSrc == 1) {
        const auto* sp = reinterpret_cast<const uint4*>(v.sources_bf16[0] + r_off);
        const uint4 x0 = __ldg(sp + hl);
        const uint4 x1 = __ldg(sp + hl + 16);
        const float ss = half_warp_sum(sum_sq_u4(x0) + sum_sq_u4(x1));
        const float rstd = rsqrtf(ss * kInv256 + cfg.eps);
        if (hl == 0) {
            if (v.rstd_out != nullptr) {
                v.rstd_out[s_off] = rstd;
            }
            if (v.alpha_out != nullptr) {
                v.alpha_out[s_off] = 1.0F;
            }
        }
        f8_set_u4(o0, x0);
        f8_set_u4(o1, x1);
        if constexpr (kHasExtras) {
            if (v.loop_emb_opt != nullptr) {
                const auto* lp = reinterpret_cast<const uint4*>(v.loop_emb_opt);
                f8_add_u4(o0, __ldg(lp + hl));
                f8_add_u4(o1, __ldg(lp + hl + 16));
                ln_rstd = rsqrtf(half_warp_sum(f8_sum_sq(o0) + f8_sum_sq(o1)) * kInv256 + cfg.eps);
            } else {
                ln_rstd = rstd;
            }
            if (v.ar_out_opt != nullptr) {
                Bf16* ar_dst = v.ar_out_opt + r_off;
                f8_store_bf16(o0, ar_dst + hl * 8);
                f8_store_bf16(o1, ar_dst + (hl + 16) * 8);
            }
        } else {
            ln_rstd = rstd;
        }
    } else {
        uint4 x0[kNumSrc];
        uint4 x1[kNumSrc];
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const auto* sp = reinterpret_cast<const uint4*>(pick_src_fwd<kNumSrc>(v, s) + r_off);
            x0[s] = __ldg(sp + hl);
            x1[s] = __ldg(sp + hl + 16);
        }

        float ss[kNumSrc];
        float dq[kNumSrc];
        const auto* qp = reinterpret_cast<const uint4*>(v.query_bf16);
        {
            const uint4 q0 = __ldg(qp + hl);
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                ss[s] = sum_sq_u4(x0[s]);
                dq[s] = dot_u4(x0[s], q0);
            }
        }
        {
            const uint4 q1 = __ldg(qp + hl + 16);
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                ss[s] += sum_sq_u4(x1[s]);
                dq[s] += dot_u4(x1[s], q1);
            }
        }

        float logits[kNumSrc];
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const float rstd = rsqrtf(half_warp_sum(ss[s]) * kInv256 + cfg.eps);
            logits[s] = half_warp_sum(dq[s]) * rstd;
            if (hl == 0 && v.rstd_out != nullptr) {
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
            if (hl == 0 && v.alpha_out != nullptr) {
                v.alpha_out[s_off + static_cast<Sz>(s)] = alpha[s];
            }
        }

#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            f8_fma_u4(o0, x0[s], alpha[s]);
        }
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            f8_fma_u4(o1, x1[s], alpha[s]);
        }

        if constexpr (kHasExtras) {
            if (v.loop_emb_opt != nullptr) {
                const auto* lp = reinterpret_cast<const uint4*>(v.loop_emb_opt);
                f8_add_u4(o0, __ldg(lp + hl));
                f8_add_u4(o1, __ldg(lp + hl + 16));
            }
            if (v.ar_out_opt != nullptr) {
                Bf16* ar_dst = v.ar_out_opt + r_off;
                f8_store_bf16(o0, ar_dst + hl * 8);
                f8_store_bf16(o1, ar_dst + (hl + 16) * 8);
            }
        }
        ln_rstd = rsqrtf(half_warp_sum(f8_sum_sq(o0) + f8_sum_sq(o1)) * kInv256 + cfg.eps);
    }

    if (hl == 0 && v.ln_rstd_out != nullptr) {
        v.ln_rstd_out[row] = ln_rstd;
    }

    Bf16* ln_dst = v.ln_out_bf16 + r_off;
    const auto* gp = reinterpret_cast<const uint4*>(v.rms_gamma_bf16);
    f8_store_rms(o0, __ldg(gp + hl), ln_rstd, ln_dst + hl * 8);
    f8_store_rms(o1, __ldg(gp + hl + 16), ln_rstd, ln_dst + (hl + 16) * 8);
}

// 1A. Half-Warp Pure-128b Zero-SMEM W=384 BlockAttnRes + RMSNorm Fwd (GH200)
//     16 lanes x 3 uint4 = 384 exact (100% pure 128-bit coalesced LDG/STG, ZERO uint2 tail!),
//     issues all kNumSrc source loads upfront before reduction for maximum HBM3 MLP,
//     8 rows/CTA, 0 B SMEM, 0 barriers, STACK: 0!
template <int kNumSrc, bool kHasExtras>
__global__ void
__launch_bounds__(kArThreads, fwd_w384_bounds_occ<kNumSrc>()) v72_block_attnres_rmsnorm_fwd_gh200_w384_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResRmsNormFwdGh200Views v
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int hw = tid >> 4;  // 0..7 (1 half-warp per row)
    const int hl = tid & 15;  // 0..15 (16 lanes x 3 uint4 = 384 exact)
    const int row = static_cast<int>(blockIdx.x) * kArHalfWarps + hw;
    if (row >= cfg.rows) {
        return;
    }

    constexpr float kInv384 = 1.0F / 384.0F;
    const Sz r_off = static_cast<Sz>(row) * 384U;
    const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(kNumSrc);

    Float8 o0{};
    Float8 o1{};
    Float8 o2{};
    float ln_rstd = 0.0F;

    if constexpr (kNumSrc == 1) {
        const auto* sp = reinterpret_cast<const uint4*>(v.sources_bf16[0] + r_off);
        const uint4 x0 = __ldg(sp + hl);
        const uint4 x1 = __ldg(sp + hl + 16);
        const uint4 x2 = __ldg(sp + hl + 32);
        const float ss = half_warp_sum(sum_sq_u4(x0) + sum_sq_u4(x1) + sum_sq_u4(x2));
        const float rstd = rsqrtf(ss * kInv384 + cfg.eps);
        if (hl == 0) {
            if (v.rstd_out != nullptr) {
                v.rstd_out[s_off] = rstd;
            }
            if (v.alpha_out != nullptr) {
                v.alpha_out[s_off] = 1.0F;
            }
        }
        f8_set_u4(o0, x0);
        f8_set_u4(o1, x1);
        f8_set_u4(o2, x2);
        if constexpr (kHasExtras) {
            if (v.loop_emb_opt != nullptr) {
                const auto* lp = reinterpret_cast<const uint4*>(v.loop_emb_opt);
                f8_add_u4(o0, __ldg(lp + hl));
                f8_add_u4(o1, __ldg(lp + hl + 16));
                f8_add_u4(o2, __ldg(lp + hl + 32));
                ln_rstd = rsqrtf(
                    half_warp_sum(f8_sum_sq(o0) + f8_sum_sq(o1) + f8_sum_sq(o2)) * kInv384 + cfg.eps
                );
            } else {
                ln_rstd = rstd;
            }
            if (v.ar_out_opt != nullptr) {
                Bf16* ar_dst = v.ar_out_opt + r_off;
                f8_store_bf16(o0, ar_dst + hl * 8);
                f8_store_bf16(o1, ar_dst + (hl + 16) * 8);
                f8_store_bf16(o2, ar_dst + (hl + 32) * 8);
            }
        } else {
            ln_rstd = rstd;
        }
    } else {
        // Issue ALL kNumSrc x 3 LDG.128 loads upfront before any reduction/rsqrtf/__expf!
        uint4 x0[kNumSrc];
        uint4 x1[kNumSrc];
        uint4 x2[kNumSrc];
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const auto* sp = reinterpret_cast<const uint4*>(pick_src_fwd<kNumSrc>(v, s) + r_off);
            x0[s] = __ldg(sp + hl);
            x1[s] = __ldg(sp + hl + 16);
            x2[s] = __ldg(sp + hl + 32);
        }

        float ss[kNumSrc];
        float dq[kNumSrc];
        const auto* qp = reinterpret_cast<const uint4*>(v.query_bf16);
        {
            const uint4 q0 = __ldg(qp + hl);
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                ss[s] = sum_sq_u4(x0[s]);
                dq[s] = dot_u4(x0[s], q0);
            }
        }
        {
            const uint4 q1 = __ldg(qp + hl + 16);
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                ss[s] += sum_sq_u4(x1[s]);
                dq[s] += dot_u4(x1[s], q1);
            }
        }
        {
            const uint4 q2 = __ldg(qp + hl + 32);
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                ss[s] += sum_sq_u4(x2[s]);
                dq[s] += dot_u4(x2[s], q2);
            }
        }

        float logits[kNumSrc];
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            const float rstd = rsqrtf(half_warp_sum(ss[s]) * kInv384 + cfg.eps);
            logits[s] = half_warp_sum(dq[s]) * rstd;
            if (hl == 0 && v.rstd_out != nullptr) {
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
            if (hl == 0 && v.alpha_out != nullptr) {
                v.alpha_out[s_off + static_cast<Sz>(s)] = alpha[s];
            }
        }

#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            f8_fma_u4(o0, x0[s], alpha[s]);
        }
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            f8_fma_u4(o1, x1[s], alpha[s]);
        }
#pragma unroll
        for (int s = 0; s < kNumSrc; ++s) {
            f8_fma_u4(o2, x2[s], alpha[s]);
        }

        if constexpr (kHasExtras) {
            if (v.loop_emb_opt != nullptr) {
                const auto* lp = reinterpret_cast<const uint4*>(v.loop_emb_opt);
                f8_add_u4(o0, __ldg(lp + hl));
                f8_add_u4(o1, __ldg(lp + hl + 16));
                f8_add_u4(o2, __ldg(lp + hl + 32));
            }
            if (v.ar_out_opt != nullptr) {
                Bf16* ar_dst = v.ar_out_opt + r_off;
                f8_store_bf16(o0, ar_dst + hl * 8);
                f8_store_bf16(o1, ar_dst + (hl + 16) * 8);
                f8_store_bf16(o2, ar_dst + (hl + 32) * 8);
            }
        }
        ln_rstd = rsqrtf(
            half_warp_sum(f8_sum_sq(o0) + f8_sum_sq(o1) + f8_sum_sq(o2)) * kInv384 + cfg.eps
        );
    }

    if (hl == 0 && v.ln_rstd_out != nullptr) {
        v.ln_rstd_out[row] = ln_rstd;
    }

    Bf16* ln_dst = v.ln_out_bf16 + r_off;
    const auto* gp = reinterpret_cast<const uint4*>(v.rms_gamma_bf16);
    f8_store_rms(o0, __ldg(gp + hl), ln_rstd, ln_dst + hl * 8);
    f8_store_rms(o1, __ldg(gp + hl + 16), ln_rstd, ln_dst + (hl + 16) * 8);
    f8_store_rms(o2, __ldg(gp + hl + 32), ln_rstd, ln_dst + (hl + 32) * 8);
}

namespace block_ops_launch_detail {

template <int kNumSrc>
void launch_ar_fwd_w256(
    unsigned int blocks,
    bool has_extras,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormFwdGh200Views& v,
    cudaStream_t stream
) {
    if (has_extras) {
        v72_block_attnres_rmsnorm_fwd_gh200_w256_kernel<kNumSrc, true>
            <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
    } else {
        v72_block_attnres_rmsnorm_fwd_gh200_w256_kernel<kNumSrc, false>
            <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
    }
    ptx::check_cuda(cudaGetLastError(), "v72_block_attnres_rmsnorm_fwd_gh200_w256");
}

template <int kNumSrc>
void launch_ar_fwd_w384(
    unsigned int blocks,
    bool has_extras,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormFwdGh200Views& v,
    cudaStream_t stream
) {
    if (has_extras) {
        v72_block_attnres_rmsnorm_fwd_gh200_w384_kernel<kNumSrc, true>
            <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
    } else {
        v72_block_attnres_rmsnorm_fwd_gh200_w384_kernel<kNumSrc, false>
            <<<blocks, kArThreads, 0U, stream>>>(cfg, v);
    }
    ptx::check_cuda(cudaGetLastError(), "v72_block_attnres_rmsnorm_fwd_gh200_w384");
}

bool launch_fwd_w256(
    int num_sources,
    unsigned int blocks,
    bool has_extras,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormFwdGh200Views& v,
    cudaStream_t stream
) {
    switch (num_sources) {
        case 1:
            launch_ar_fwd_w256<1>(blocks, has_extras, cfg, v, stream);
            return true;
        case 2:
            launch_ar_fwd_w256<2>(blocks, has_extras, cfg, v, stream);
            return true;
        case 3:
            launch_ar_fwd_w256<3>(blocks, has_extras, cfg, v, stream);
            return true;
        case 4:
            launch_ar_fwd_w256<4>(blocks, has_extras, cfg, v, stream);
            return true;
        default:
            return false;
    }
}

bool launch_fwd_w384(
    int num_sources,
    unsigned int blocks,
    bool has_extras,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormFwdGh200Views& v,
    cudaStream_t stream
) {
    switch (num_sources) {
        case 1:
            launch_ar_fwd_w384<1>(blocks, has_extras, cfg, v, stream);
            return true;
        case 2:
            launch_ar_fwd_w384<2>(blocks, has_extras, cfg, v, stream);
            return true;
        case 3:
            launch_ar_fwd_w384<3>(blocks, has_extras, cfg, v, stream);
            return true;
        case 4:
            launch_ar_fwd_w384<4>(blocks, has_extras, cfg, v, stream);
            return true;
        default:
            return false;
    }
}

}  // namespace block_ops_launch_detail

}  // namespace hydra3::v72::gh200
