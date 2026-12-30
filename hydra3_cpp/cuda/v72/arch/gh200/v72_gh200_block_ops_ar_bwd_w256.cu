#include "v72_gh200_block_ops_attn_detail.cuh"
#include "v72_gh200_block_ops_launch.cuh"

namespace hydra3::v72::gh200 {

// 4-256. Full-Warp Zero-SMEM-x Parallel-LDG.128 W=256 BlockAttnRes + RMSNorm Backward (GH200)
//        32 lanes x 1 uint4 = 256 exact: eliminates 16 KiB s_x SMEM staging & serial source
//        load+dot loop! Issues all kNumSrc __ldg + d_ln_out upfront in parallel with upfront
//        L1 prefetches on d_sources (0 regs!), loads cur ONE source at a time and computes
//        r/dz_r/cs on-the-fly in the store loop (-22+ regs vs cur_s[4]/r_v/dz_r_v/cs_v),
//        keeps d_res_hist warm in GH200's 50 MB L2 via normal ptx::st_global_v4_u32, uses
//        4 KiB (8 KiB with loop_emb) bank-conflict-free SMEM (192 KiB L1), 8/7/6/5 CTAs/SM
//        (64/72/80/96 regs -> STACK: 0 guaranteed across all 16 template instantiations!).
template <int kNumSrc, bool kHasLoopEmb, bool kOverwriteAll>
__global__ void
__launch_bounds__(kArThreads, bwd_w256_bounds_occ<kNumSrc>()) v72_block_attnres_rmsnorm_bwd_gh200_w256_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResRmsNormBwdGh200Views v,
    BlockAttnResBwdGh200Opts opts
) {
    __shared__ float4 s_dg4[kArWarps][2][32];  // 4 KiB, 0 bank conflicts (reused to flush dq)
    __shared__ float4 s_dle4[kHasLoopEmb ? kArWarps : 1][kHasLoopEmb ? 2 : 1][kHasLoopEmb ? 32 : 1];

    if constexpr (kOverwriteAll) {
        (void)opts;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    s_dg4[warp][0][lane] = z4;
    s_dg4[warp][1][lane] = z4;
    if constexpr (kHasLoopEmb) {
        s_dle4[warp][0][lane] = z4;
        s_dle4[warp][1][lane] = z4;
    } else {
        (void)s_dle4;
    }

    Float8 dq{};
    if constexpr (kNumSrc == 1) {
        (void)dq;
    }

    constexpr float kInv256 = 1.0F / 256.0F;
    const int total_warps = static_cast<int>(gridDim.x) * kArWarps;
    const int global_warp = static_cast<int>(blockIdx.x) * kArWarps + warp;

#pragma unroll 1
    for (int row = global_warp; row < cfg.rows; row += total_warps) {
        asm volatile("" : "+r"(row));
        const Sz r_off = static_cast<Sz>(row) * 256U;

        if constexpr (kNumSrc == 1 && !kHasLoopEmb) {
            const auto* sp = reinterpret_cast<const uint4*>(v.sources_bf16[0] + r_off);
            const auto* dyp = reinterpret_cast<const uint4*>(v.d_ln_out_bf16 + r_off);
            const auto* gp = reinterpret_cast<const uint4*>(v.rms_gamma_bf16);
            Bf16* dvp = v.d_sources_bf16_io[0] + r_off;
            const float ln_rstd = __ldg(v.ln_rstd + row);

            const uint4 x = __ldg(sp + lane);
            const uint4 dy = __ldg(dyp + lane);
            uint4 cur{};
            if constexpr (!kOverwriteAll) {
                const Bf16* cur_base =
                    (opts.last_skip_src_opt != nullptr) ? (opts.last_skip_src_opt + r_off) : dvp;
                cur = reinterpret_cast<const uint4*>(cur_base)[lane];
            } else {
                (void)cur;
            }

            const uint4 g = __ldg(gp + lane);
            const float dot = u4_rms_bwd_dot(dy, x, g);
            const float coeff = warp_sum_uniform(dot) * (ln_rstd * ln_rstd * ln_rstd) * kInv256;

            float dg0 = 0.0F;
            float dg1 = 0.0F;
            float dg2 = 0.0F;
            float dg3 = 0.0F;
            const U32 u0 = rms_bwd_out_pair(dy.x, x.x, g.x, ln_rstd, coeff, dg0, dg1);
            const U32 u1 = rms_bwd_out_pair(dy.y, x.y, g.y, ln_rstd, coeff, dg2, dg3);
            {
                float4 a = s_dg4[warp][0][lane];
                a.x += dg0;
                a.y += dg1;
                a.z += dg2;
                a.w += dg3;
                s_dg4[warp][0][lane] = a;
            }
            dg0 = 0.0F;
            dg1 = 0.0F;
            dg2 = 0.0F;
            dg3 = 0.0F;
            const U32 u2 = rms_bwd_out_pair(dy.z, x.z, g.z, ln_rstd, coeff, dg0, dg1);
            const U32 u3 = rms_bwd_out_pair(dy.w, x.w, g.w, ln_rstd, coeff, dg2, dg3);
            {
                float4 b = s_dg4[warp][1][lane];
                b.x += dg0;
                b.y += dg1;
                b.z += dg2;
                b.w += dg3;
                s_dg4[warp][1][lane] = b;
            }

            const uint4 dh = make_uint4(u0, u1, u2, u3);
            Bf16* dst = dvp + static_cast<Sz>(lane) * 8U;
            if constexpr (kOverwriteAll) {
                ptx::st_global_v4_u32(dst, dh);
            } else {
                ptx::st_global_v4_u32(dst, add_u4_bf16(cur, dh));
            }
        } else if constexpr (kNumSrc == 1) {
            const auto* sp = reinterpret_cast<const uint4*>(v.sources_bf16[0] + r_off);
            const auto* dyp = reinterpret_cast<const uint4*>(v.d_ln_out_bf16 + r_off);
            const auto* gp = reinterpret_cast<const uint4*>(v.rms_gamma_bf16);
            Bf16* dvp = v.d_sources_bf16_io[0] + r_off;
            const float ln_rstd = __ldg(v.ln_rstd + row);

            const uint4 x = __ldg(sp + lane);
            const uint4 dy = __ldg(dyp + lane);
            uint4 cur{};
            if constexpr (!kOverwriteAll) {
                const Bf16* cur_base =
                    (opts.last_skip_src_opt != nullptr) ? (opts.last_skip_src_opt + r_off) : dvp;
                cur = reinterpret_cast<const uint4*>(cur_base)[lane];
            } else {
                (void)cur;
            }

            Float8 ar{};
            f8_set_u4(ar, x);
            if (v.loop_emb_opt != nullptr) {
                f8_add_u4(ar, __ldg(reinterpret_cast<const uint4*>(v.loop_emb_opt) + lane));
            }
            const uint4 g = __ldg(gp + lane);
            const float dot = f8_rms_bwd_dot(dy, ar, g);
            const float coeff = warp_sum_uniform(dot) * (ln_rstd * ln_rstd * ln_rstd) * kInv256;
            const uint4 dh =
                f8_rms_bwd_u4_sred<true>(dy, ar, g, ln_rstd, coeff, s_dg4, s_dle4, warp, lane);
            Bf16* dst = dvp + static_cast<Sz>(lane) * 8U;
            if constexpr (kOverwriteAll) {
                ptx::st_global_v4_u32(dst, dh);
            } else {
                ptx::st_global_v4_u32(dst, add_u4_bf16(cur, dh));
            }
        } else {
            const Sz s_off = static_cast<Sz>(row) * static_cast<Sz>(kNumSrc);
            const auto* dyp = reinterpret_cast<const uint4*>(v.d_ln_out_bf16 + r_off);
            const auto* qp = reinterpret_cast<const uint4*>(v.query_bf16);
            const auto* gp = reinterpret_cast<const uint4*>(v.rms_gamma_bf16);

            // 1. Issue ALL kNumSrc source loads + d_ln_out + row scalars upfront in parallel
            //    using normal __ldg (zero asm volatile load fences) and prefetch d_sources into
            //    L1 upfront (0 regs!) so HBM3e/L2 latency hides behind Phases 2-4.
            uint4 x[kNumSrc];
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                const auto* sp =
                    reinterpret_cast<const uint4*>(pick_src_bwd<kNumSrc>(v, s) + r_off);
                x[s] = __ldg(sp + lane);
            }
            const uint4 dy = __ldg(dyp + lane);
            float a_v[kNumSrc];
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                a_v[s] = __ldg(v.alpha + s_off + static_cast<Sz>(s));
            }
            const float ln_rstd = __ldg(v.ln_rstd + row);
            if constexpr (!kOverwriteAll) {
#pragma unroll
                for (int s = 0; s < kNumSrc; ++s) {
                    const bool use_skip = (s == kNumSrc - 1) && (opts.last_skip_src_opt != nullptr);
                    const Bf16* pf_base = use_skip ? (opts.last_skip_src_opt + r_off)
                                                   : (pick_dsrc_bwd<kNumSrc>(v, s) + r_off);
                    ptx::prefetch_global_l1(reinterpret_cast<const uint4*>(pf_base) + lane);
                }
            }

            // 2. Recompute ar in FP32 registers and qdot_s = dot(q, x_s).
            Float8 ar{};
            float qd_part[kNumSrc];
            {
                const uint4 qv = __ldg(qp + lane);
#pragma unroll
                for (int s = 0; s < kNumSrc; ++s) {
                    f8_fma_u4(ar, x[s], a_v[s]);
                    qd_part[s] = dot_u4(qv, x[s]);
                }
            }
            if constexpr (kHasLoopEmb) {
                if (v.loop_emb_opt != nullptr) {
                    f8_add_u4(ar, __ldg(reinterpret_cast<const uint4*>(v.loop_emb_opt) + lane));
                }
            }
            float qdot[kNumSrc];
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                qdot[s] = warp_sum_uniform(qd_part[s]);
            }

            // 3. Fused Pre-Sublayer RMSNorm Backward (dy arrived during phase 2).
            const uint4 g = __ldg(gp + lane);
            const float dot = f8_rms_bwd_dot(dy, ar, g);
            const float coeff = warp_sum_uniform(dot) * (ln_rstd * ln_rstd * ln_rstd) * kInv256;
            const uint4 dh = f8_rms_bwd_u4_sred<
                kHasLoopEmb>(dy, ar, g, ln_rstd, coeff, s_dg4, s_dle4, warp, lane);

            // 4. AttnRes Backward reductions & warp-uniform m (ar/dy/g are now dead).
            float da_part[kNumSrc];
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                da_part[s] = dot_u4(dh, x[s]);
            }
            float dalpha[kNumSrc];
            float m = 0.0F;
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                dalpha[s] = warp_sum_uniform(da_part[s]);
                m = fmaf(a_v[s], dalpha[s], m);
            }

            // 5. Register-accumulated d_query + L2-warm 128-bit stores: load cur ONE source
            //    at a time (warm in L1 from Phase 1 prefetch) and compute r/dz_r/cs on-the-fly
            //    so cur_s[4]/r_v[4]/dz_r_v[4]/cs_v[4] are never held simultaneously (-22+ regs!).
            const uint4 qv = __ldg(qp + lane);
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                const float r = __ldg(v.rstd_src + s_off + static_cast<Sz>(s));
                const float dz_r = a_v[s] * (dalpha[s] - m) * r;
                const float cs = dz_r * r * r * qdot[s] * kInv256;
                Bf16* dst_row = pick_dsrc_bwd<kNumSrc>(v, s) + r_off;
                uint4 cur{};
                if constexpr (!kOverwriteAll) {
                    const bool use_skip = (s == kNumSrc - 1) && (opts.last_skip_src_opt != nullptr);
                    const Bf16* cur_base = use_skip ? (opts.last_skip_src_opt + r_off) : dst_row;
                    cur = reinterpret_cast<const uint4*>(cur_base)[lane];
                }
                const U32 u0 = attnres_bwd_pair_t<
                    kOverwriteAll>(x[s].x, dh.x, qv.x, cur.x, a_v[s], dz_r, cs, dq.v0, dq.v1);
                const U32 u1 = attnres_bwd_pair_t<
                    kOverwriteAll>(x[s].y, dh.y, qv.y, cur.y, a_v[s], dz_r, cs, dq.v2, dq.v3);
                const U32 u2 = attnres_bwd_pair_t<
                    kOverwriteAll>(x[s].z, dh.z, qv.z, cur.z, a_v[s], dz_r, cs, dq.v4, dq.v5);
                const U32 u3 = attnres_bwd_pair_t<
                    kOverwriteAll>(x[s].w, dh.w, qv.w, cur.w, a_v[s], dz_r, cs, dq.v6, dq.v7);
                ptx::st_global_v4_u32(
                    dst_row + static_cast<Sz>(lane) * 8U,
                    make_uint4(u0, u1, u2, u3)
                );
            }
        }

        if (row + total_warps < cfg.rows) {
            const Sz next_r_off = static_cast<Sz>(row + total_warps) * 256U;
            ptx::prefetch_global_l1(
                reinterpret_cast<const uint4*>(v.sources_bf16[0] + next_r_off) + lane
            );
            ptx::prefetch_global_l1(
                reinterpret_cast<const uint4*>(v.d_ln_out_bf16 + next_r_off) + lane
            );
        }
    }

    __syncthreads();
    if (v.d_rms_gamma_f32_io != nullptr) {
        flush_warp_sred8_v4(s_dg4, tid, v.d_rms_gamma_f32_io);
    }
    if constexpr (kNumSrc > 1) {
        if (v.d_query_f32_io != nullptr) {
            __syncthreads();
            s_dg4[warp][0][lane] = make_float4(dq.v0, dq.v1, dq.v2, dq.v3);
            s_dg4[warp][1][lane] = make_float4(dq.v4, dq.v5, dq.v6, dq.v7);
            __syncthreads();
            flush_warp_sred8_v4(s_dg4, tid, v.d_query_f32_io);
        }
    }
    if constexpr (kHasLoopEmb) {
        if (v.d_loop_emb_f32_io != nullptr) {
            flush_warp_sred8_v4(s_dle4, tid, v.d_loop_emb_f32_io);
        }
    }
}

namespace block_ops_launch_detail {

template <int kNumSrc>
void launch_ar_bwd_w256_impl(
    unsigned int blocks,
    bool has_le,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormBwdGh200Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
) {
    if (has_le) {
        if (opts.overwrite_all) {
            v72_block_attnres_rmsnorm_bwd_gh200_w256_kernel<kNumSrc, true, true>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
        } else {
            v72_block_attnres_rmsnorm_bwd_gh200_w256_kernel<kNumSrc, true, false>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
        }
    } else {
        if (opts.overwrite_all) {
            v72_block_attnres_rmsnorm_bwd_gh200_w256_kernel<kNumSrc, false, true>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
        } else {
            v72_block_attnres_rmsnorm_bwd_gh200_w256_kernel<kNumSrc, false, false>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
        }
    }
    ptx::check_cuda(cudaGetLastError(), "v72_block_attnres_rmsnorm_bwd_gh200_w256");
}

namespace {

template <int kNumSrc>
bool set_ar_bwd_w256_ns_attrs() noexcept {
    const void* lo[2] = {
        reinterpret_cast<const void*>(
            v72_block_attnres_rmsnorm_bwd_gh200_w256_kernel<kNumSrc, false, false>
        ),
        reinterpret_cast<const void*>(
            v72_block_attnres_rmsnorm_bwd_gh200_w256_kernel<kNumSrc, false, true>
        )
    };
    const void* hi[2] = {
        reinterpret_cast<const void*>(
            v72_block_attnres_rmsnorm_bwd_gh200_w256_kernel<kNumSrc, true, false>
        ),
        reinterpret_cast<const void*>(
            v72_block_attnres_rmsnorm_bwd_gh200_w256_kernel<kNumSrc, true, true>
        )
    };
    return set_carveout_attrs(lo, 2, 25) && set_carveout_attrs(hi, 2, 35);
}

}  // namespace

void ensure_ar_bwd_w256_smem_gh200(cudaStream_t stream) noexcept {
    static std::atomic<std::uint64_t> done_mask{0ULL};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return;
    }
    const std::uint64_t bit = std::uint64_t{1U} << static_cast<unsigned int>(dev);
    if ((done_mask.load(std::memory_order_relaxed) & bit) != 0ULL) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return;
    }
    bool ok = true;
    ok = set_ar_bwd_w256_ns_attrs<1>() && ok;
    ok = set_ar_bwd_w256_ns_attrs<2>() && ok;
    ok = set_ar_bwd_w256_ns_attrs<3>() && ok;
    ok = set_ar_bwd_w256_ns_attrs<4>() && ok;
    if (ok) {
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

bool launch_ar_bwd_w256(
    int num_sources,
    unsigned int blocks,
    bool has_le,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormBwdGh200Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
) {
    switch (num_sources) {
        case 1:
            launch_ar_bwd_w256_impl<1>(blocks, has_le, cfg, v, opts, stream);
            return true;
        case 2:
            launch_ar_bwd_w256_impl<2>(blocks, has_le, cfg, v, opts, stream);
            return true;
        case 3:
            launch_ar_bwd_w256_impl<3>(blocks, has_le, cfg, v, opts, stream);
            return true;
        case 4:
            launch_ar_bwd_w256_impl<4>(blocks, has_le, cfg, v, opts, stream);
            return true;
        default:
            return false;
    }
}

}  // namespace block_ops_launch_detail

}  // namespace hydra3::v72::gh200
