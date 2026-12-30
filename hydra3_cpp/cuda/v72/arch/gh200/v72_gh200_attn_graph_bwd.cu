#include "v72_gh200_attn_graph_launch.cuh"

namespace hydra3::v72::gh200 {
namespace {

template <bool kRecomputeAttnRaw, int kNumEdges>
__global__ void
__launch_bounds__(kThreads, kBwdMinBlocksGh200) v72_attn_g1_fused_qk_graph_bwd_gh200_kernel(
    AttnG1FusedQkGraphConfig cfg,
    AttnG1FusedQkGraphBwdGh200Views v
) {
    extern __shared__ __align__(1024) std::uint8_t smem_raw[];
    auto& smem = *reinterpret_cast<AttnBwdFusedQkGraphSmem*>(smem_raw);
    const int tid = static_cast<int>(threadIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int b_stride = static_cast<int>(gridDim.x);
    const bool want_dbg = (v.d_b_graph_f32_io != nullptr);

    load_gamma_bf16_smem(smem.s_qg, smem.s_kg, v.gamma_q_bf16, v.gamma_k_bf16, sz(h) * sz(kD));
    // Zero rows 48..63 of s_do_qn once (128 uint4 = 1 per thread) for SS WGMMA 3 safety.
    reinterpret_cast<uint4*>(smem.s_do_qn)[kWgmmaRows * kOTiles + tid] = uint4{};
    float* s_bg_tmp = reinterpret_cast<float*>(smem.s_v_p.mat);
    if (tid < kNumEdges) {
        s_bg_tmp[tid] = (v.b_graph_bf16 != nullptr)
            ? (__bfloat162float(__ldg(v.b_graph_bf16 + sz(h * kNumEdges + tid))) * kLog2E)
            : 0.0F;
    }
    if (v.dgamma_q_f32_io != nullptr || v.dgamma_k_f32_io != nullptr) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        if (warp < 3) {
            smem.s_dgamma[0][warp][lane] = make_float2(0.0F, 0.0F);
            smem.s_dgamma[1][warp][lane] = make_float2(0.0F, 0.0F);
        }
    }
    if (want_dbg) {
        for (int idx = tid; idx < kS * kBgPairs; idx += kThreads) {
            const int r = idx / kBgPairs;
            const int p = idx - r * kBgPairs;
            smem.s_ds_sum2[r][p] = make_float2(0.0F, 0.0F);
        }
    }
    __syncthreads();
    precompute_bgraph_h2_smem<kNumEdges>(smem.s_bg_h2, s_bg_tmp);
    __syncthreads();

    // Overlap gamma/LUT/s_ds_sum2 prologue with preceding W_o dX GEMM tail via Hopper PDL.
    pdl_wait();

    int b = (static_cast<int>(blockIdx.x) + (h * b_stride) / cfg.heads) % b_stride;
    if (b < cfg.batch) {
        const BatchLayout hl0 = make_layout(b, h, cfg.heads);
        cp_async_qkv_triple<kSmemRows, kWgmmaRows>(
            smem.s_q_raw[0],
            smem.s_k_raw[0],
            smem.s_v_p.mat,
            v.qgkv_bf16,
            hl0.qo,
            hl0.w,
            hl0.qs
        );
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    int stg = 0;
    while (b < cfg.batch) {
        const int b_nxt = b + b_stride;
        const BatchLayout hl = make_layout(b, h, cfg.heads);
        float lse0 = 0.0F;
        float lse1 = 0.0F;
        {
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int r0 = warp * 16 + (lane >> 2);
            const int r1 = r0 + 8;
            if (warp_lt3()) {
                const float* lse_base = v.lse + hl.lo;
                lse0 = (r0 < kS) ? (lse_base[static_cast<U32>(r0)] * kLog2E) : 0.0F;
                if (warp < 2) {
                    lse1 = lse_base[static_cast<U32>(r1)] * kLog2E;
                }
            }
            if (v.rstd_k != nullptr) {
                if (tid < kS) {
                    smem.s_k_rstd[stg][tid] = v.rstd_k[(hl.bt + sz(tid)) * sz(cfg.heads) + sz(h)];
                } else if (tid < kSmemRows) {
                    smem.s_k_rstd[stg][tid] = 0.0F;
                }
            }
            if (v.rstd_q != nullptr) {
                if (tid < kS) {
                    smem.s_q_rstd[stg][tid] = v.rstd_q[(hl.bt + sz(tid)) * sz(cfg.heads) + sz(h)];
                } else if (tid < kSmemRows) {
                    smem.s_q_rstd[stg][tid] = 0.0F;
                }
            }
        }

        // Wait for Q_cur (s_q_raw[stg]), K_cur (s_k_raw[stg]), V_cur (s_v_p) + sync rstd tables.
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // Phase 1a: K_raw -> K_norm (s_kn_ds) + SMEM Q_raw -> FragA fa (0 HBM reads!).
        FragA fa;
        {
            const RstdOut kro{smem.s_k_rstd[stg], nullptr, 0U, 0, 1};
            norm_smem_4warp<kWgmmaRows>(
                smem.s_k_raw[stg],
                smem.s_kn_ds.mat,
                kro,
                smem.s_kg,
                v.rstd_k != nullptr,
                cfg.rms_eps
            );
            load_q_norm_smem_bwd(
                fa,
                smem.s_q_raw[stg],
                smem.s_q_rstd[stg],
                v.rstd_q != nullptr,
                smem.s_qg,
                cfg.rms_eps
            );
        }
        __syncthreads();
#if HYDRA3_V72_GH200_HAS_WGMMA
        fence_proxy_async_cta();
#endif

        // Phase 1b: WGMMA 1 S = Q_norm @ K_norm^T OVERLAPPED with cp.async(G_cur, dO_cur [, attn_raw]).
        FragP pa{};
        {
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int g_col = lane & 3;
            const int r0 = warp * 16 + (lane >> 2);
            const int r1 = r0 + 8;
            const bool has_r0 = (r0 < kS);
            const int r0_safe = has_r0 ? r0 : 0;
            const float sc_l2 = kScale * kLog2E;
            float s[20];
#if HYDRA3_V72_GH200_HAS_WGMMA
            wgmma_nt_64x40_issue(s, fa, smem.s_kn_ds.mat);
            cp_async_g_do_pair<kSmemRows>(
                smem.s_q_raw[stg ^ 1],
                smem.s_k_raw[stg ^ 1],
                v.qgkv_bf16,
                hl.go,
                hl.qs,
                v.d_out_gated_bf16,
                hl.no,
                hl.w
            );
            if constexpr (!kRecomputeAttnRaw) {
                cp_async_mat_rows<kWgmmaRows>(smem.s_do_qn, v.attn_raw_bf16, hl.no, hl.w);
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            wgmma_nt_64x40_wait(s, fa);
#else
            cp_async_g_do_pair<kSmemRows>(
                smem.s_q_raw[stg ^ 1],
                smem.s_k_raw[stg ^ 1],
                v.qgkv_bf16,
                hl.go,
                hl.qs,
                v.d_out_gated_bf16,
                hl.no,
                hl.w
            );
            if constexpr (!kRecomputeAttnRaw) {
                cp_async_mat_rows<kWgmmaRows>(smem.s_do_qn, v.attn_raw_bf16, hl.no, hl.w);
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            if (warp_lt3()) {
#pragma unroll
                for (int t = 0; t < kNTiles; ++t) {
                    gemm_nt(&s[t * 4], fa, smem.s_kn_ds.mat, t);
                }
            }
#endif
            if (warp_lt3()) {
                auto pack_p0 = [&](int t, U32& p0) {
                    const int tb = t * 4;
                    const int c0 = t * 8 + g_col * 2;
                    const float2 b01 = h2_to_f2(smem.s_bg_h2[r0_safe][t * 4 + g_col]);
                    const float q0 =
                        has_r0 ? fast_exp2f(fmaf(s[tb + 0], sc_l2, b01.x) - lse0) : 0.0F;
                    const float q1 = (has_r0 && c0 + 1 < kS)
                        ? fast_exp2f(fmaf(s[tb + 1], sc_l2, b01.y) - lse0)
                        : 0.0F;
                    p0 = pack_bf16x2(q0, q1);
                };
                pack_p0(0, pa[0].x);
                pack_p0(1, pa[0].z);
                pack_p0(2, pa[1].x);
                pack_p0(3, pa[1].z);
                pack_p0(4, pa[2].x);
                if (warp < 2) {
                    auto pack_p1 = [&](int t, U32& p1) {
                        const int tb = t * 4;
                        const int c0 = t * 8 + g_col * 2;
                        const float2 b23 = h2_to_f2(smem.s_bg_h2[r1][t * 4 + g_col]);
                        const float q2 = fast_exp2f(fmaf(s[tb + 2], sc_l2, b23.x) - lse1);
                        const float q3 =
                            (c0 + 1 < kS) ? fast_exp2f(fmaf(s[tb + 3], sc_l2, b23.y) - lse1) : 0.0F;
                        p1 = pack_bf16x2(q2, q3);
                    };
                    pack_p1(0, pa[0].y);
                    pack_p1(1, pa[0].w);
                    pack_p1(2, pa[1].y);
                    pack_p1(3, pa[1].w);
                    pack_p1(4, pa[2].y);
                }
            }
        }

        // Phase 1c: optional WGMMA 2 O = P @ V -> 100% SMEM gate bwd (0 HBM reads!) -> dG, dO_raw, D_i.
        float d_i0 = 0.0F;
        float d_i1 = 0.0F;
        {
            if constexpr (kRecomputeAttnRaw) {
                float o[32];
#if HYDRA3_V72_GH200_HAS_WGMMA
                wgmma_pv_64x64_issue(o, pa, smem.s_v_p.mat);
                wgmma_pv_64x64_wait(o, pa);
#else
                if (warp_lt3()) {
#pragma unroll
                    for (int tj = 0; tj < kOTiles; ++tj) {
                        gemm_pv(&o[tj * 4], pa, smem.s_v_p.mat, tj);
                    }
                }
#endif
                if (warp_lt3()) {
#pragma unroll
                    for (int kk = 0; kk < kKSteps; ++kk) {
                        const int b0 = (kk * 2) * 4;
                        const int b1 = (kk * 2 + 1) * 4;
                        const uint4 f{
                            pack_bf16x2(o[b0 + 0], o[b0 + 1]),
                            pack_bf16x2(o[b0 + 2], o[b0 + 3]),
                            pack_bf16x2(o[b1 + 0], o[b1 + 1]),
                            pack_bf16x2(o[b1 + 2], o[b1 + 3]),
                        };
#if HYDRA3_V72_GH200_HAS_WGMMA
                        store_frag_a_tile_48_u(smem.s_do_qn, kk, f);
#else
                        store_frag_a_tile_rows<kWgmmaRows>(smem.s_do_qn, kk, f);
#endif
                    }
                }
            }
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
            bwd_gate_rows_smem<kWgmmaRows>(
                smem.s_do_qn,
                smem.s_k_raw[stg ^ 1],
                smem.s_q_raw[stg ^ 1],
                v.dqgkv_bf16_out + hl.go,
                hl.qs,
                d_i0,
                d_i1
            );
#if !HYDRA3_V72_GH200_HAS_WGMMA
            __syncwarp();
            load_a_frags_rows<kWgmmaRows>(fa, smem.s_do_qn);
#endif
        }
        __syncthreads();
#if HYDRA3_V72_GH200_HAS_WGMMA
        fence_proxy_async_cta();
#endif

        // Phase 2: WGMMA 3 dP = dO_raw @ V^T OVERLAPPED with next-batch Q/K cp.async into
        // s_q_raw[stg^1] & s_k_raw[stg^1] -> store P into s_v_p + compute dS (pa) & s_ds_sum2.
        {
            float dp[20];
#if HYDRA3_V72_GH200_HAS_WGMMA
            wgmma_nt_64x40_ss_issue(dp, smem.s_do_qn, smem.s_v_p.mat);
            if (b_nxt < cfg.batch) {
                const BatchLayout hn = make_layout(b_nxt, h, cfg.heads);
                cp_async_qk_pair<kSmemRows>(
                    smem.s_q_raw[stg ^ 1],
                    smem.s_k_raw[stg ^ 1],
                    v.qgkv_bf16,
                    hn.qo,
                    hn.w,
                    hn.qs
                );
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            wgmma_nt_64x40_ss_wait(dp);
            __syncthreads();
            store_p_48x64_u(smem.s_v_p.mat, pa);
#else
            if (b_nxt < cfg.batch) {
                const BatchLayout hn = make_layout(b_nxt, h, cfg.heads);
                cp_async_qk_pair<kSmemRows>(
                    smem.s_q_raw[stg ^ 1],
                    smem.s_k_raw[stg ^ 1],
                    v.qgkv_bf16,
                    hn.qo,
                    hn.w,
                    hn.qs
                );
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            if (warp_lt3()) {
#pragma unroll
                for (int t = 0; t < kNTiles; ++t) {
                    gemm_nt(&dp[t * 4], fa, smem.s_v_p.mat, t);
                }
            }
            __syncthreads();
            store_p(smem.s_v_p.pmat, pa);
#endif
            if (warp_lt3()) {
                const int warp = tid >> 5;
                const int lane = tid & 31;
                const int g_col = lane & 3;
                const int r0 = warp * 16 + (lane >> 2);
                const int r1 = r0 + 8;
                const bool has_r0 = (r0 < kS);
                auto pack_ds0 = [&](int t, U32& p0) {
                    const int tb = t * 4;
                    const float2 f0 = bf2_to_f2(p0);
                    const float db0 = f0.x * (dp[tb + 0] - d_i0);
                    const float db1 = f0.y * (dp[tb + 1] - d_i0);
                    if (want_dbg && has_r0) {
                        const int p_col = t * 4 + g_col;
                        float2 cur = smem.s_ds_sum2[r0][p_col];
                        cur.x += db0;
                        cur.y += db1;
                        smem.s_ds_sum2[r0][p_col] = cur;
                    }
                    p0 = pack_bf16x2(db0 * kScale, db1 * kScale);
                };
                pack_ds0(0, pa[0].x);
                pack_ds0(1, pa[0].z);
                pack_ds0(2, pa[1].x);
                pack_ds0(3, pa[1].z);
                pack_ds0(4, pa[2].x);
                if (warp < 2) {
                    auto pack_ds1 = [&](int t, U32& p1) {
                        const int tb = t * 4;
                        const float2 f1 = bf2_to_f2(p1);
                        const float db2 = f1.x * (dp[tb + 2] - d_i1);
                        const float db3 = f1.y * (dp[tb + 3] - d_i1);
                        if (want_dbg) {
                            const int p_col = t * 4 + g_col;
                            float2 cur = smem.s_ds_sum2[r1][p_col];
                            cur.x += db2;
                            cur.y += db3;
                            smem.s_ds_sum2[r1][p_col] = cur;
                        }
                        p1 = pack_bf16x2(db2 * kScale, db3 * kScale);
                    };
                    pack_ds1(0, pa[0].y);
                    pack_ds1(1, pa[0].w);
                    pack_ds1(2, pa[1].y);
                    pack_ds1(3, pa[1].w);
                    pack_ds1(4, pa[2].y);
                }
            }
        }
        __syncthreads();
#if HYDRA3_V72_GH200_HAS_WGMMA
        fence_proxy_async_cta();

        // Phase 3+4 OVERLAPPED: issue WGMMA 4 (dV = P^T @ dO) AND WGMMA 5 (dQ = dS @ K_norm)
        // back-to-back on disjoint SMEM/regs; wait_group 1 drains dV so dV STG.128, next_V
        // cp.async, and Q_raw -> Q_norm ALL execute while WGMMA 5 runs on TensorCores!
        {
            float dv[32];
            float dqn[32];
            wgmma_tn_64x64_issue(dv, smem.s_v_p.mat, smem.s_do_qn);
            wgmma_pv_64x64_issue(dqn, pa, smem.s_kn_ds.mat);
            asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            wgmma_fence_f32(dv);
            store_o32_bf16_opt(dv, v.dqgkv_bf16_out, hl.vo, hl.qs);
            __syncthreads();
            if (b_nxt < cfg.batch) {
                const BatchLayout hn = make_layout(b_nxt, h, cfg.heads);
                cp_async_mat_rows<kWgmmaRows>(smem.s_v_p.mat, v.qgkv_bf16, hn.vo, hn.qs);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            {
                const RstdOut qro{smem.s_q_rstd[stg], nullptr, 0U, 0, 1};
                norm_smem_4warp_impl<kWgmmaRows, true>(
                    smem.s_q_raw[stg],
                    smem.s_do_qn,
                    qro,
                    smem.s_qg,
                    cfg.rms_eps
                );
            }
            wgmma_pv_64x64_wait(dqn, pa);
            __syncthreads();
            store_p_48x64_u(smem.s_kn_ds.mat, pa);
            bwd_qk_norm_from_o32_smem(
                dqn,
                smem.s_q_raw[stg],
                smem.s_q_rstd[stg],
                smem.s_qg,
                v.dqgkv_bf16_out + hl.qo,
                static_cast<U32>(hl.qs),
                v.dgamma_q_f32_io != nullptr,
                &smem.s_dgamma[0][0][0]
            );
        }
#else
        {
            FragP a_tr;
            load_tr_p(a_tr, smem.s_v_p.pmat);
            mma_store_bf16(smem.s_do_qn, a_tr, v.dqgkv_bf16_out, hl.vo, hl.qs);
        }
        __syncthreads();
        {
            float dqn[32];
            if (b_nxt < cfg.batch) {
                const BatchLayout hn = make_layout(b_nxt, h, cfg.heads);
                cp_async_mat_rows<kWgmmaRows>(smem.s_v_p.mat, v.qgkv_bf16, hn.vo, hn.qs);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            if (warp_lt3()) {
#pragma unroll
                for (int tj = 0; tj < kOTiles; ++tj) {
                    gemm_pv(&dqn[tj * 4], pa, smem.s_kn_ds.mat, tj);
                }
            }
            {
                const RstdOut qro{smem.s_q_rstd[stg], nullptr, 0U, 0, 1};
                norm_smem_4warp_impl<kWgmmaRows, true>(
                    smem.s_q_raw[stg],
                    smem.s_do_qn,
                    qro,
                    smem.s_qg,
                    cfg.rms_eps
                );
            }
            __syncthreads();
            store_p(smem.s_kn_ds.pmat, pa);
            bwd_qk_norm_from_o32_smem(
                dqn,
                smem.s_q_raw[stg],
                smem.s_q_rstd[stg],
                smem.s_qg,
                v.dqgkv_bf16_out + hl.qo,
                static_cast<U32>(hl.qs),
                v.dgamma_q_f32_io != nullptr,
                &smem.s_dgamma[0][0][0]
            );
        }
#endif
        __syncthreads();
#if HYDRA3_V72_GH200_HAS_WGMMA
        fence_proxy_async_cta();
#endif

        // Phase 5: WGMMA 6 dK_norm = dS^T @ Q_norm -> fused SMEM dK QK-RMSNorm bwd.
        // Next Q/K/V are already in flight from Phases 2 & 3/4 -> zero trailing sync/prefetch!
        {
            float dkn[32];
#if HYDRA3_V72_GH200_HAS_WGMMA
            wgmma_tn_64x64_issue(dkn, smem.s_kn_ds.mat, smem.s_do_qn);
            wgmma_tn_64x64_wait(dkn);
#else
            FragP a_tr;
            load_tr_p(a_tr, smem.s_kn_ds.pmat);
            if (warp_lt3()) {
#pragma unroll
                for (int tj = 0; tj < kOTiles; ++tj) {
                    gemm_pv(&dkn[tj * 4], a_tr, smem.s_do_qn, tj);
                }
            }
#endif
            bwd_qk_norm_from_o32_smem(
                dkn,
                smem.s_k_raw[stg],
                smem.s_k_rstd[stg],
                smem.s_kg,
                v.dqgkv_bf16_out + hl.ko,
                static_cast<U32>(hl.qs),
                v.dgamma_k_f32_io != nullptr,
                &smem.s_dgamma[1][0][0]
            );
        }

        b = b_nxt;
        stg ^= 1;
    }

    // Sync final Phase 5 dK / s_dgamma writes before releasing downstream PDL & CTA epilogues.
    __syncthreads();
    pdl_trigger();

    // CTA Epilogue 1: reduce Warps 0..2 dgamma -> red.global.v4.f32.add!
    if (v.dgamma_q_f32_io != nullptr || v.dgamma_k_f32_io != nullptr) {
        int i = tid - (kThreads - kD / 4);
        if (i >= 0) {
            asm volatile("" : "+r"(i));
            const Sz off = sz(h) * sz(kD) + sz(i * 4);
            if (v.dgamma_q_f32_io != nullptr) {
                const float4 w0 = reinterpret_cast<const float4*>(smem.s_dgamma[0][0])[i];
                const float4 w1 = reinterpret_cast<const float4*>(smem.s_dgamma[0][1])[i];
                const float4 w2 = reinterpret_cast<const float4*>(smem.s_dgamma[0][2])[i];
                ptx::red_global_add_v4_f32(
                    v.dgamma_q_f32_io + off,
                    w0.x + w1.x + w2.x,
                    w0.y + w1.y + w2.y,
                    w0.z + w1.z + w2.z,
                    w0.w + w1.w + w2.w
                );
            }
            if (v.dgamma_k_f32_io != nullptr) {
                const float4 w0 = reinterpret_cast<const float4*>(smem.s_dgamma[1][0])[i];
                const float4 w1 = reinterpret_cast<const float4*>(smem.s_dgamma[1][1])[i];
                const float4 w2 = reinterpret_cast<const float4*>(smem.s_dgamma[1][2])[i];
                ptx::red_global_add_v4_f32(
                    v.dgamma_k_f32_io + off,
                    w0.x + w1.x + w2.x,
                    w0.y + w1.y + w2.y,
                    w0.z + w1.z + w2.z,
                    w0.w + w1.w + w2.w
                );
            }
        }
    }

    // CTA Epilogue 2: single-pass 39x39 -> kNumEdges reduction into idle s_v_p + red.global.v4.
    // Both 16*4=64 B and 24*4=96 B per head stay 16B-aligned for red.global.v4.f32.add.
    if (want_dbg) {
        float* s_bg_acc = reinterpret_cast<float*>(smem.s_v_p.mat);
        if (tid < kNumEdges) {
            s_bg_acc[tid] = 0.0F;
        }
        __syncthreads();
        for (int idx = tid; idx < kS * kS; idx += kThreads) {
            const int rr = idx / kS;
            const int cc = idx - rr * kS;
            const float2 v2 = smem.s_ds_sum2[rr][cc >> 1];
            const float val = ((cc & 1) == 0) ? v2.x : v2.y;
            atomicAdd(&s_bg_acc[gh200_edge_lut_at<kNumEdges>(idx)], val);
        }
        __syncthreads();
        if (tid < kNumEdges / 4) {
            const int e0 = tid * 4;
            ptx::red_global_add_v4_f32(
                v.d_b_graph_f32_io + sz(h * kNumEdges + e0),
                s_bg_acc[e0 + 0],
                s_bg_acc[e0 + 1],
                s_bg_acc[e0 + 2],
                s_bg_acc[e0 + 3]
            );
        }
    }
}

}  // namespace

cudaError_t launch_v72_attn_g1_fused_qk_graph_bwd_gh200_impl(
    int num_edges,
    dim3 grid,
    const AttnG1FusedQkGraphConfig& cfg,
    const AttnG1FusedQkGraphBwdGh200Views& v,
    cudaStream_t stream
) noexcept {
    using attn_graph_launch_detail::BwdKernelFn;
    const BwdKernelFn b_false_16 = v72_attn_g1_fused_qk_graph_bwd_gh200_kernel<false, kEdges>;
    const BwdKernelFn b_true_16 = v72_attn_g1_fused_qk_graph_bwd_gh200_kernel<true, kEdges>;
    const BwdKernelFn b_false_24 =
        v72_attn_g1_fused_qk_graph_bwd_gh200_kernel<false, kEdgesDirected>;
    const BwdKernelFn b_true_24 = v72_attn_g1_fused_qk_graph_bwd_gh200_kernel<true, kEdgesDirected>;
    return attn_graph_launch_detail::launch_bwd_edges_attn_graph(
        num_edges,
        grid,
        cfg,
        v,
        stream,
        b_false_16,
        b_true_16,
        b_false_24,
        b_true_24
    );
}

}  // namespace hydra3::v72::gh200
