#include "v72_gh200_block_ops_attn_detail.cuh"
#include "v72_gh200_block_ops_launch.cuh"

namespace hydra3::v72::gh200 {

// 4. Half-Warp Pure-128b Zero-Bank-Conflict BlockAttnRes + RMSNorm (+ optional loop_emb) Backward
//    16 lanes x 3 uint4 = 384 exact (100% pure 128-bit coalesced LDG/STG, ZERO uint2 tail!),
//    warp-combined stride-1 float4 s_dg4/s_dq4[4][6][16] (0 bank conflicts + 16x fewer s_dq4
//    SMEM ops by accumulating dq in regs across kNumSrc!), 8 rows/CTA, 48-64 rows/SM, STACK: 0!
template <int kNumSrc, bool kHasLoopEmb, bool kOverwriteAll>
__global__ void
__launch_bounds__(kArThreads, bwd_w384_bounds_occ<kNumSrc, kHasLoopEmb>()) v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel(
    BlockAttnResV72Config cfg,
    BlockAttnResRmsNormBwdGh200Views v,
    BlockAttnResBwdGh200Opts opts
) {
    __shared__ uint4
        s_x[kNumSrc > 1 ? kArHalfWarps : 1][kNumSrc > 1 ? kNumSrc : 1][kNumSrc > 1 ? 48 : 1];
    __shared__ float4 s_dg4[kArWarps][6][16];
    __shared__ float4 s_dq4[kNumSrc > 1 ? kArWarps : 1][kNumSrc > 1 ? 6 : 1][kNumSrc > 1 ? 16 : 1];
    __shared__ float s_dle[kHasLoopEmb ? 384 : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..3
    const int hw = tid >> 4;  // 0..7 (1 half-warp per row)
    const int hw_hi = hw & 1;  // 0 or 1 within warp
    const int hl = tid & 15;  // 0..15

    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    if (hw_hi == 0) {
#pragma unroll
        for (int sl = 0; sl < 6; ++sl) {
            s_dg4[warp][sl][hl] = z4;
            if constexpr (kNumSrc > 1) {
                s_dq4[warp][sl][hl] = z4;
            }
        }
    }
    if constexpr (kHasLoopEmb) {
        for (int j = tid; j < 384; j += kArThreads) {
            s_dle[j] = 0.0F;
        }
        __syncthreads();
    }

    constexpr float kInv384 = 1.0F / 384.0F;
    const int total_hw = static_cast<int>(gridDim.x) * kArHalfWarps;
    const int warp_base_row = (static_cast<int>(blockIdx.x) * kArWarps + warp) * 2;

#pragma unroll 1
    for (int warp_row = warp_base_row; warp_row < cfg.rows; warp_row += total_hw) {
        asm volatile("" : "+r"(warp_row));
        const int row = warp_row + hw_hi;
        const bool valid = (row < cfg.rows);
        const Sz r_off = static_cast<Sz>(valid ? row : 0) * 384U;

        uint4 dh0 = uint4{};
        uint4 dh1 = uint4{};
        uint4 dh2 = uint4{};
        float qdot[kNumSrc > 1 ? kNumSrc : 1]{};

        if constexpr (kNumSrc == 1 && !kHasLoopEmb) {
            const auto* sp = reinterpret_cast<const uint4*>(v.sources_bf16[0] + r_off);
            const auto* dyp = reinterpret_cast<const uint4*>(v.d_ln_out_bf16 + r_off);
            const auto* gp = reinterpret_cast<const uint4*>(v.rms_gamma_bf16);
            const float ln_rstd = valid ? __ldg(v.ln_rstd + row) : 0.0F;
            if constexpr (!kOverwriteAll) {
                if (valid) {
                    const Bf16* pf0 = (opts.last_skip_src_opt != nullptr)
                        ? (opts.last_skip_src_opt + r_off)
                        : (v.d_sources_bf16_io[0] + r_off);
                    const auto* pf4 = reinterpret_cast<const uint4*>(pf0);
                    ptx::prefetch_global_l1(pf4 + hl);
                    ptx::prefetch_global_l1(pf4 + hl + 16);
                    ptx::prefetch_global_l1(pf4 + hl + 32);
                }
            }
            const uint4 dy0 = valid ? __ldg(dyp + hl) : uint4{};
            const uint4 dy1 = valid ? __ldg(dyp + hl + 16) : uint4{};
            const uint4 dy2 = valid ? __ldg(dyp + hl + 32) : uint4{};
            const uint4 x0 = valid ? __ldg(sp + hl) : uint4{};
            const uint4 x1 = valid ? __ldg(sp + hl + 16) : uint4{};
            const uint4 x2 = valid ? __ldg(sp + hl + 32) : uint4{};
            const float dot = valid ? (u4_rms_bwd_dot(dy0, x0, __ldg(gp + hl)) +
                                       u4_rms_bwd_dot(dy1, x1, __ldg(gp + hl + 16)) +
                                       u4_rms_bwd_dot(dy2, x2, __ldg(gp + hl + 32)))
                                    : 0.0F;
            const float coeff = half_warp_sum_full(dot) * (ln_rstd * ln_rstd * ln_rstd) * kInv384;

            auto do_rms_ns1 = [&](int c, uint4 dy_c, uint4 x_c) -> uint4 {
                float dg0 = 0.0F;
                float dg1 = 0.0F;
                float dg2 = 0.0F;
                float dg3 = 0.0F;
                float dg4 = 0.0F;
                float dg5 = 0.0F;
                float dg6 = 0.0F;
                float dg7 = 0.0F;
                uint4 out{};
                if (valid) {
                    const uint4 g_c = __ldg(gp + hl + c * 16);
                    const U32 u0 = rms_bwd_out_pair(dy_c.x, x_c.x, g_c.x, ln_rstd, coeff, dg0, dg1);
                    const U32 u1 = rms_bwd_out_pair(dy_c.y, x_c.y, g_c.y, ln_rstd, coeff, dg2, dg3);
                    const U32 u2 = rms_bwd_out_pair(dy_c.z, x_c.z, g_c.z, ln_rstd, coeff, dg4, dg5);
                    const U32 u3 = rms_bwd_out_pair(dy_c.w, x_c.w, g_c.w, ln_rstd, coeff, dg6, dg7);
                    out = make_uint4(u0, u1, u2, u3);
                }
                accum_warp_sred8(s_dg4, warp, hw_hi, hl, c, dg0, dg1, dg2, dg3, dg4, dg5, dg6, dg7);
                return out;
            };
            dh0 = do_rms_ns1(0, dy0, x0);
            dh1 = do_rms_ns1(1, dy1, x1);
            dh2 = do_rms_ns1(2, dy2, x2);
        } else {
            Float8 ar0{};
            Float8 ar1{};
            Float8 ar2{};
            if constexpr (kNumSrc == 1) {
                if (valid) {
                    const auto* sp = reinterpret_cast<const uint4*>(v.sources_bf16[0] + r_off);
                    const uint4 x0 = __ldg(sp + hl);
                    const uint4 x1 = __ldg(sp + hl + 16);
                    const uint4 x2 = __ldg(sp + hl + 32);
                    const auto* dyp_pf = reinterpret_cast<const uint4*>(v.d_ln_out_bf16 + r_off);
                    ptx::prefetch_global_l1(dyp_pf + hl);
                    ptx::prefetch_global_l1(dyp_pf + hl + 16);
                    ptx::prefetch_global_l1(dyp_pf + hl + 32);
                    f8_set_u4(ar0, x0);
                    f8_set_u4(ar1, x1);
                    f8_set_u4(ar2, x2);
                }
            } else {
                const auto* qp = reinterpret_cast<const uint4*>(v.query_bf16);
                float qd_part[kNumSrc];
#pragma unroll
                for (int s = 0; s < kNumSrc; ++s) {
                    if (valid) {
                        const auto* sp =
                            reinterpret_cast<const uint4*>(pick_src_bwd<kNumSrc>(v, s) + r_off);
                        const uint4 x0 = __ldg(sp + hl);
                        const uint4 x1 = __ldg(sp + hl + 16);
                        const uint4 x2 = __ldg(sp + hl + 32);
                        if (s + 1 < kNumSrc) {
                            const auto* sp_n = reinterpret_cast<const uint4*>(
                                pick_src_bwd<kNumSrc>(v, s + 1) + r_off
                            );
                            ptx::prefetch_global_l1(sp_n + hl);
                            ptx::prefetch_global_l1(sp_n + hl + 16);
                            ptx::prefetch_global_l1(sp_n + hl + 32);
                        } else {
                            const auto* dyp_pf =
                                reinterpret_cast<const uint4*>(v.d_ln_out_bf16 + r_off);
                            ptx::prefetch_global_l1(dyp_pf + hl);
                            ptx::prefetch_global_l1(dyp_pf + hl + 16);
                            ptx::prefetch_global_l1(dyp_pf + hl + 32);
                        }
                        s_x[hw][s][hl] = x0;
                        s_x[hw][s][hl + 16] = x1;
                        s_x[hw][s][hl + 32] = x2;
                        const float a = __ldg(
                            v.alpha + static_cast<Sz>(row) * static_cast<Sz>(kNumSrc) +
                            static_cast<Sz>(s)
                        );
                        f8_fma_u4(ar0, x0, a);
                        f8_fma_u4(ar1, x1, a);
                        f8_fma_u4(ar2, x2, a);
                        qd_part[s] = dot_u4(__ldg(qp + hl), x0) + dot_u4(__ldg(qp + hl + 16), x1) +
                            dot_u4(__ldg(qp + hl + 32), x2);
                    } else {
                        qd_part[s] = 0.0F;
                    }
                }
#pragma unroll
                for (int s = 0; s < kNumSrc; ++s) {
                    qdot[s] = half_warp_sum_full(qd_part[s]);
                }
            }
            if constexpr (kHasLoopEmb) {
                if (valid && v.loop_emb_opt != nullptr) {
                    const auto* lp = reinterpret_cast<const uint4*>(v.loop_emb_opt);
                    f8_add_u4(ar0, __ldg(lp + hl));
                    f8_add_u4(ar1, __ldg(lp + hl + 16));
                    f8_add_u4(ar2, __ldg(lp + hl + 32));
                }
            }

            const auto* dyp = reinterpret_cast<const uint4*>(v.d_ln_out_bf16 + r_off);
            const auto* gp = reinterpret_cast<const uint4*>(v.rms_gamma_bf16);
            const float ln_rstd = valid ? __ldg(v.ln_rstd + row) : 0.0F;

            if constexpr (!kOverwriteAll) {
                if (valid) {
                    const Bf16* pf0 = (kNumSrc == 1 && opts.last_skip_src_opt != nullptr)
                        ? (opts.last_skip_src_opt + r_off)
                        : (v.d_sources_bf16_io[0] + r_off);
                    const auto* pf4 = reinterpret_cast<const uint4*>(pf0);
                    ptx::prefetch_global_l1(pf4 + hl);
                    ptx::prefetch_global_l1(pf4 + hl + 16);
                    ptx::prefetch_global_l1(pf4 + hl + 32);
                }
            }

            const uint4 dy0 = valid ? __ldg(dyp + hl) : uint4{};
            const uint4 dy1 = valid ? __ldg(dyp + hl + 16) : uint4{};
            const uint4 dy2 = valid ? __ldg(dyp + hl + 32) : uint4{};
            const float dot = valid ? (f8_rms_bwd_dot(dy0, ar0, __ldg(gp + hl)) +
                                       f8_rms_bwd_dot(dy1, ar1, __ldg(gp + hl + 16)) +
                                       f8_rms_bwd_dot(dy2, ar2, __ldg(gp + hl + 32)))
                                    : 0.0F;
            const float coeff = half_warp_sum_full(dot) * (ln_rstd * ln_rstd * ln_rstd) * kInv384;

            auto do_rms_f8 = [&](int c, uint4 dy_c, const Float8& ar_c) -> uint4 {
                const int idx = hl + c * 16;
                const int col0 = idx * 8;
                const uint4 g_c = valid ? __ldg(gp + idx) : uint4{};
                float dg0 = 0.0F;
                float dg1 = 0.0F;
                float dg2 = 0.0F;
                float dg3 = 0.0F;
                float dg4 = 0.0F;
                float dg5 = 0.0F;
                float dg6 = 0.0F;
                float dg7 = 0.0F;
                const U32 u0 = f8_rms_bwd_pair<kHasLoopEmb>(
                    dy_c.x,
                    ar_c.v0,
                    ar_c.v1,
                    g_c.x,
                    ln_rstd,
                    coeff,
                    valid,
                    hw_hi,
                    dg0,
                    dg1,
                    s_dle,
                    col0
                );
                const U32 u1 = f8_rms_bwd_pair<kHasLoopEmb>(
                    dy_c.y,
                    ar_c.v2,
                    ar_c.v3,
                    g_c.y,
                    ln_rstd,
                    coeff,
                    valid,
                    hw_hi,
                    dg2,
                    dg3,
                    s_dle,
                    col0 + 2
                );
                const U32 u2 = f8_rms_bwd_pair<kHasLoopEmb>(
                    dy_c.z,
                    ar_c.v4,
                    ar_c.v5,
                    g_c.z,
                    ln_rstd,
                    coeff,
                    valid,
                    hw_hi,
                    dg4,
                    dg5,
                    s_dle,
                    col0 + 4
                );
                const U32 u3 = f8_rms_bwd_pair<kHasLoopEmb>(
                    dy_c.w,
                    ar_c.v6,
                    ar_c.v7,
                    g_c.w,
                    ln_rstd,
                    coeff,
                    valid,
                    hw_hi,
                    dg6,
                    dg7,
                    s_dle,
                    col0 + 6
                );
                accum_warp_sred8(s_dg4, warp, hw_hi, hl, c, dg0, dg1, dg2, dg3, dg4, dg5, dg6, dg7);
                return make_uint4(u0, u1, u2, u3);
            };
            dh0 = do_rms_f8(0, dy0, ar0);
            dh1 = do_rms_f8(1, dy1, ar1);
            dh2 = do_rms_f8(2, dy2, ar2);
        }

        if constexpr (kNumSrc == 1) {
            (void)qdot;
            if (valid) {
                Bf16* dvp = v.d_sources_bf16_io[0] + r_off;
                if constexpr (kOverwriteAll) {
                    ptx::st_global_v4_u32(dvp + hl * 8, dh0);
                    ptx::st_global_v4_u32(dvp + (hl + 16) * 8, dh1);
                    ptx::st_global_v4_u32(dvp + (hl + 32) * 8, dh2);
                } else {
                    const Bf16* cur_base = (opts.last_skip_src_opt != nullptr)
                        ? (opts.last_skip_src_opt + r_off)
                        : dvp;
                    const auto* cp = reinterpret_cast<const uint4*>(cur_base);
                    ptx::st_global_v4_u32(dvp + hl * 8, add_u4_bf16(cp[hl], dh0));
                    ptx::st_global_v4_u32(dvp + (hl + 16) * 8, add_u4_bf16(cp[hl + 16], dh1));
                    ptx::st_global_v4_u32(dvp + (hl + 32) * 8, add_u4_bf16(cp[hl + 32], dh2));
                }
            }
            if (row + total_hw < cfg.rows) {
                const auto* nsp = reinterpret_cast<const uint4*>(
                    v.sources_bf16[0] + static_cast<Sz>(row + total_hw) * 384U
                );
                ptx::prefetch_global_l1(nsp + hl);
                ptx::prefetch_global_l1(nsp + hl + 16);
                ptx::prefetch_global_l1(nsp + hl + 32);
            }
        } else {
            const Sz s_off = static_cast<Sz>(valid ? row : 0) * static_cast<Sz>(kNumSrc);
            float da_part[kNumSrc];
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                da_part[s] = valid
                    ? (dot_u4(dh0, s_x[hw][s][hl]) + dot_u4(dh1, s_x[hw][s][hl + 16]) +
                       dot_u4(dh2, s_x[hw][s][hl + 32]))
                    : 0.0F;
            }
            float dalpha[kNumSrc];
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                dalpha[s] = half_warp_sum_full(da_part[s]);
            }

            float a_v[kNumSrc];
            float m = 0.0F;
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                a_v[s] = valid ? __ldg(v.alpha + s_off + static_cast<Sz>(s)) : 0.0F;
                m = fmaf(a_v[s], dalpha[s], m);
            }
            float dz_r_v[kNumSrc];
            float cs_v[kNumSrc];
#pragma unroll
            for (int s = 0; s < kNumSrc; ++s) {
                const float r = valid ? __ldg(v.rstd_src + s_off + static_cast<Sz>(s)) : 0.0F;
                const float dz_r = a_v[s] * (dalpha[s] - m) * r;
                dz_r_v[s] = dz_r;
                cs_v[s] = dz_r * r * r * qdot[s] * kInv384;
            }

            const auto* qp = reinterpret_cast<const uint4*>(v.query_bf16);
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const int idx = hl + c * 16;
                const int col = idx * 8;
                const uint4 dh_c = (c == 0) ? dh0 : ((c == 1) ? dh1 : dh2);
                const uint4 q_c = valid ? __ldg(qp + idx) : uint4{};

                // Upfront parallel LDG.128 of d_sources[0..kNumSrc-1] for chunk c!
                uint4 cur_s[kNumSrc]{};
                if constexpr (!kOverwriteAll) {
#pragma unroll
                    for (int s = 0; s < kNumSrc; ++s) {
                        if (valid) {
                            const bool use_skip =
                                (s == kNumSrc - 1) && (opts.last_skip_src_opt != nullptr);
                            const Bf16* cur_base = use_skip
                                ? (opts.last_skip_src_opt + r_off)
                                : (pick_dsrc_bwd<kNumSrc>(v, s) + r_off);
                            cur_s[s] = *reinterpret_cast<const uint4*>(cur_base + col);
                            if (c < 2) {
                                ptx::prefetch_global_l1(cur_base + (idx + 16) * 8);
                            }
                        }
                    }
                } else {
                    (void)cur_s;
                }

                float dq0 = 0.0F;
                float dq1 = 0.0F;
                float dq2 = 0.0F;
                float dq3 = 0.0F;
                float dq4 = 0.0F;
                float dq5 = 0.0F;
                float dq6 = 0.0F;
                float dq7 = 0.0F;
#pragma unroll
                for (int s = 0; s < kNumSrc; ++s) {
                    if (valid) {
                        const uint4 x_c = s_x[hw][s][idx];
                        uint4 cur{};
                        if constexpr (!kOverwriteAll) {
                            cur = cur_s[s];
                        }
                        const U32 u0 = attnres_bwd_pair(
                            x_c.x,
                            dh_c.x,
                            q_c.x,
                            cur.x,
                            a_v[s],
                            dz_r_v[s],
                            cs_v[s],
                            dq0,
                            dq1
                        );
                        const U32 u1 = attnres_bwd_pair(
                            x_c.y,
                            dh_c.y,
                            q_c.y,
                            cur.y,
                            a_v[s],
                            dz_r_v[s],
                            cs_v[s],
                            dq2,
                            dq3
                        );
                        const U32 u2 = attnres_bwd_pair(
                            x_c.z,
                            dh_c.z,
                            q_c.z,
                            cur.z,
                            a_v[s],
                            dz_r_v[s],
                            cs_v[s],
                            dq4,
                            dq5
                        );
                        const U32 u3 = attnres_bwd_pair(
                            x_c.w,
                            dh_c.w,
                            q_c.w,
                            cur.w,
                            a_v[s],
                            dz_r_v[s],
                            cs_v[s],
                            dq6,
                            dq7
                        );
                        ptx::st_global_v4_u32(
                            pick_dsrc_bwd<kNumSrc>(v, s) + r_off + col,
                            make_uint4(u0, u1, u2, u3)
                        );
                    }
                }
                accum_warp_sred8(s_dq4, warp, hw_hi, hl, c, dq0, dq1, dq2, dq3, dq4, dq5, dq6, dq7);
            }

            if (row + total_hw < cfg.rows) {
                const auto* nsp = reinterpret_cast<const uint4*>(
                    v.sources_bf16[0] + static_cast<Sz>(row + total_hw) * 384U
                );
                ptx::prefetch_global_l1(nsp + hl);
                ptx::prefetch_global_l1(nsp + hl + 16);
                ptx::prefetch_global_l1(nsp + hl + 32);
            }
        }
    }

    __syncthreads();
    if (v.d_rms_gamma_f32_io != nullptr) {
        flush_sred4_slots_v4(s_dg4, tid, v.d_rms_gamma_f32_io);
    }
    if constexpr (kNumSrc > 1) {
        if (v.d_query_f32_io != nullptr) {
            flush_sred4_slots_v4(s_dq4, tid, v.d_query_f32_io);
        }
    }
    if constexpr (kHasLoopEmb) {
        if (v.d_loop_emb_f32_io != nullptr && tid < 96) {
            const int j0 = tid * 4;
            ptx::red_global_add_v4_f32(
                v.d_loop_emb_f32_io + j0,
                s_dle[j0],
                s_dle[j0 + 1],
                s_dle[j0 + 2],
                s_dle[j0 + 3]
            );
        }
    }
}

namespace block_ops_launch_detail {

template <int kNumSrc>
void launch_ar_bwd_w384_impl(
    unsigned int blocks,
    bool has_le,
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormBwdGh200Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
) {
    if (has_le) {
        if (opts.overwrite_all) {
            v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel<kNumSrc, true, true>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
        } else {
            v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel<kNumSrc, true, false>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
        }
    } else {
        if (opts.overwrite_all) {
            v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel<kNumSrc, false, true>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
        } else {
            v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel<kNumSrc, false, false>
                <<<blocks, kArThreads, 0U, stream>>>(cfg, v, opts);
        }
    }
    ptx::check_cuda(cudaGetLastError(), "v72_block_attnres_rmsnorm_bwd_gh200_w384");
}

namespace {

template <int kNumSrc>
bool set_ar_bwd_w384_ns_attrs(int pct) noexcept {
    const void* fns[4] = {
        reinterpret_cast<const void*>(
            v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel<kNumSrc, false, false>
        ),
        reinterpret_cast<const void*>(
            v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel<kNumSrc, false, true>
        ),
        reinterpret_cast<const void*>(
            v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel<kNumSrc, true, false>
        ),
        reinterpret_cast<const void*>(
            v72_block_attnres_rmsnorm_bwd_gh200_w384_kernel<kNumSrc, true, true>
        )
    };
    return set_carveout_attrs(fns, 4, pct);
}

}  // namespace

void ensure_ar_bwd_w384_smem_gh200(cudaStream_t stream) noexcept {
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
    ok = set_ar_bwd_w384_ns_attrs<1>(50) && ok;
    ok = set_ar_bwd_w384_ns_attrs<2>(90) && ok;
    ok = set_ar_bwd_w384_ns_attrs<3>(100) && ok;
    ok = set_ar_bwd_w384_ns_attrs<4>(100) && ok;
    if (ok) {
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

bool launch_ar_bwd_w384(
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
            launch_ar_bwd_w384_impl<1>(blocks, has_le, cfg, v, opts, stream);
            return true;
        case 2:
            launch_ar_bwd_w384_impl<2>(blocks, has_le, cfg, v, opts, stream);
            return true;
        case 3:
            launch_ar_bwd_w384_impl<3>(blocks, has_le, cfg, v, opts, stream);
            return true;
        case 4:
            launch_ar_bwd_w384_impl<4>(blocks, has_le, cfg, v, opts, stream);
            return true;
        default:
            return false;
    }
}

}  // namespace block_ops_launch_detail

}  // namespace hydra3::v72::gh200
