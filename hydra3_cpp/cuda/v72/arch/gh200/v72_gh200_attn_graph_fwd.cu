#include "v72_gh200_attn_graph_launch.cuh"

namespace hydra3::v72::gh200 {
namespace {

template <bool kWriteRaw, int kNumEdges>
__global__ void
__launch_bounds__(kThreads, kFwdMinBlocksGh200) v72_attn_g1_fused_qk_graph_fwd_gh200_kernel(
    AttnG1FusedQkGraphConfig cfg,
    AttnG1FusedQkGraphFwdGh200Views v
) {
    __shared__ AttnFwdFusedQkGraphSmem smem;
    const int tid = static_cast<int>(threadIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int b_stride = static_cast<int>(gridDim.x);
    const int b0 = (static_cast<int>(blockIdx.x) + (h * b_stride) / cfg.heads) % b_stride;

    load_gamma_bf16_smem(smem.s_qg, smem.s_kg, v.gamma_q_bf16, v.gamma_k_bf16, sz(h) * sz(kD));
    float* s_bg_tmp = reinterpret_cast<float*>(smem.sq);
    if (tid < kNumEdges) {
        s_bg_tmp[tid] = (v.b_graph_bf16 != nullptr)
            ? (__bfloat162float(__ldg(v.b_graph_bf16 + sz(h * kNumEdges + tid))) * kLog2E)
            : 0.0F;
    }
    __syncthreads();
    precompute_bgraph_h2_smem<kNumEdges>(smem.s_bg_h2, s_bg_tmp);
    __syncthreads();

    // Overlap weight/LUT prologue with preceding W_qgkv GEMM tail via Hopper PDL.
    pdl_wait();

    if (b0 < cfg.batch) {
        const BatchLayout hl0 = make_layout(b0, h, cfg.heads);
        cp_async_qkv_triple<kSmemRows, kWgmmaRows>(
            smem.sq,
            smem.sk[0],
            smem.sv[0],
            v.qgkv_bf16,
            hl0.qo,
            hl0.w,
            hl0.qs
        );
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
    }

    const float sc_l2 = kScale * kLog2E;
    int stg = 0;
    for (int b = b0; b < cfg.batch; b += b_stride, stg ^= 1) {
        const int b_nxt = b + b_stride;
        const BatchLayout hl = make_layout(b, h, cfg.heads);

        // Zero top-of-loop barrier! Previous iteration's WGMMA 2 already drained QKV(b) into
        // (sq, sk[stg], sv[stg]) while Gate Epilogue only read sk[stg^1], so Warp 3 immediately
        // starts normalizing K(b) in parallel with Warps 0..1 finishing prev Gate + Q_norm(b)!
        FragA qa;
        {
            load_q_norm_smem_fwd(qa, smem.sq, v.rstd_q_out, smem.s_qg, hl, h, cfg);
            const RstdOut kro{nullptr, v.rstd_k_out, hl.bt, h, cfg.heads};
            norm_smem_k_w23_fwd(smem.sk[stg], kro, smem.s_kg, cfg.rms_eps);
            __syncthreads();
#if HYDRA3_V72_GH200_HAS_WGMMA
            fence_proxy_async_cta();
#endif
        }

        FragP pa{};
        {
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int g_col = lane & 3;
            const int r0 = warp * 16 + (lane >> 2);
            const int r1 = r0 + 8;
            const bool has_r0 = (r0 < kS);
            const int r0_safe = has_r0 ? r0 : 0;
            Bf16* sk_cur = smem.sk[stg];
            float s[20];
#if HYDRA3_V72_GH200_HAS_WGMMA
            wgmma_nt_64x40_issue(s, qa, sk_cur);
            // Next Q/K/V streams across WGMMA 1 + Softmax + WGMMA 2 (~390+ cycles!).
            if (b_nxt < cfg.batch) {
                const BatchLayout hn = make_layout(b_nxt, h, cfg.heads);
                cp_async_qkv_triple<kSmemRows, kWgmmaRows>(
                    smem.sq,
                    smem.sk[stg ^ 1],
                    smem.sv[stg ^ 1],
                    v.qgkv_bf16,
                    hn.qo,
                    hn.w,
                    hn.qs
                );
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            wgmma_nt_64x40_wait(s, qa);
#else
            if (b_nxt < cfg.batch) {
                const BatchLayout hn = make_layout(b_nxt, h, cfg.heads);
                cp_async_qkv_triple<kSmemRows, kWgmmaRows>(
                    smem.sq,
                    smem.sk[stg ^ 1],
                    smem.sv[stg ^ 1],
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
                    gemm_nt(&s[t * 4], qa, sk_cur, t);
                }
            }
#endif
            // 4-cycle zero-skew WAR barrier releasing sk[stg], then stream G_cur into sk[stg]
            // across Softmax + WGMMA 2 (eliminates dedicated 5 KiB sg buffer).
            __syncthreads();
            cp_async_mat_rows<kSmemRows>(sk_cur, v.qgkv_bf16, hl.go, hl.qs);
            asm volatile("cp.async.commit_group;\n" ::: "memory");

            if (warp_lt3()) {
                float mx0 = -INFINITY;
                float mx1 = -INFINITY;
#pragma unroll
                for (int t = 0; t < kNTiles; ++t) {
                    const int tb = t * 4;
                    const bool has_odd = (t < kNTiles - 1 || g_col < 3);
                    const float2 b01 = h2_to_f2(smem.s_bg_h2[r0_safe][t * 4 + g_col]);
                    s[tb + 0] = fmaf(s[tb + 0], sc_l2, b01.x);
                    s[tb + 1] = has_odd ? fmaf(s[tb + 1], sc_l2, b01.y) : -INFINITY;
                    mx0 = fmaxf(mx0, fmaxf(s[tb + 0], s[tb + 1]));
                    if (warp_lt2()) {
                        const float2 b23 = h2_to_f2(smem.s_bg_h2[r1][t * 4 + g_col]);
                        s[tb + 2] = fmaf(s[tb + 2], sc_l2, b23.x);
                        s[tb + 3] = has_odd ? fmaf(s[tb + 3], sc_l2, b23.y) : -INFINITY;
                        mx1 = fmaxf(mx1, fmaxf(s[tb + 2], s[tb + 3]));
                    }
                }
                mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 1));
                mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 2));
                if (warp_lt2()) {
                    mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 1));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 2));
                }

                float sum0a = 0.0F;
                float sum0b = 0.0F;
                float sum1a = 0.0F;
                float sum1b = 0.0F;
#pragma unroll
                for (int t = 0; t < kNTiles; ++t) {
                    const int tb = t * 4;
                    const bool has_odd = (t < kNTiles - 1 || g_col < 3);
                    s[tb + 0] = fast_exp2f(s[tb + 0] - mx0);
                    s[tb + 1] = has_odd ? fast_exp2f(s[tb + 1] - mx0) : 0.0F;
                    sum0a += s[tb + 0];
                    sum0b += s[tb + 1];
                    if (warp_lt2()) {
                        s[tb + 2] = fast_exp2f(s[tb + 2] - mx1);
                        s[tb + 3] = has_odd ? fast_exp2f(s[tb + 3] - mx1) : 0.0F;
                        sum1a += s[tb + 2];
                        sum1b += s[tb + 3];
                    }
                }
                const float sum0 = shfl_sum<2>(sum0a + sum0b);
                const float inv0 = has_r0 ? fast_rcpf(sum0) : 0.0F;
                float inv1 = 0.0F;
                if (warp_lt2()) {
                    const float sum1 = shfl_sum<2>(sum1a + sum1b);
                    inv1 = fast_rcpf(sum1);
                    if (v.lse_out != nullptr && g_col == 0) {
                        const Sz lo = sz(b * cfg.heads + h) * sz(kS);
                        v.lse_out[lo + sz(r1)] = (mx1 + fast_log2f(sum1)) * kLn2;
                    }
                }
                if (v.lse_out != nullptr && g_col == 0) {
                    const Sz lo = sz(b * cfg.heads + h) * sz(kS);
                    st_if(has_r0, v.lse_out, lo + sz(r0), (mx0 + fast_log2f(sum0)) * kLn2);
                }

#pragma unroll
                for (int kk = 0; kk < kPSteps; ++kk) {
                    const int t0 = kk * 2;
                    const int t1 = t0 + 1;
                    pa[kk].x = pack_bf16x2(s[t0 * 4 + 0] * inv0, s[t0 * 4 + 1] * inv0);
                    pa[kk].z = (t1 < kNTiles)
                        ? pack_bf16x2(s[t1 * 4 + 0] * inv0, s[t1 * 4 + 1] * inv0)
                        : 0U;
                    if (warp < 2) {
                        pa[kk].y = pack_bf16x2(s[t0 * 4 + 2] * inv1, s[t0 * 4 + 3] * inv1);
                        pa[kk].w = (t1 < kNTiles)
                            ? pack_bf16x2(s[t1 * 4 + 2] * inv1, s[t1 * 4 + 3] * inv1)
                            : 0U;
                    }
                }
            }
        }

        {
            float o[32];
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int row_grp = lane >> 2;
            const int g_col = lane & 3;
            const int r0 = warp * 16 + row_grp;
            const int r1 = r0 + 8;
#if HYDRA3_V72_GH200_HAS_WGMMA
            wgmma_pv_64x64_issue(o, pa, smem.sv[stg]);
            // Drain both G_cur (in sk[stg]) and next Q/K/V (in sq, sk[stg^1], sv[stg^1])
            // 100% OVERLAPPED with WGMMA 2 on TensorCores -> zero top-of-loop barrier!
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
            wgmma_pv_64x64_wait(o, pa);
#else
            if (warp_lt3()) {
#pragma unroll
                for (int tj = 0; tj < kOTiles; ++tj) {
                    gemm_pv(&o[tj * 4], pa, smem.sv[stg], tj);
                }
            }
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
#endif

            if (warp_lt3()) {
                const bool has_r0 = (r0 < kS);
                Bf16* og_base = v.out_gated_bf16 + hl.no;
                Bf16* raw_base = kWriteRaw ? (v.attn_raw_bf16_out + hl.no) : nullptr;
                const U32 w32 = static_cast<U32>(hl.w);
                const U32 g_row_base = static_cast<U32>(__cvta_generic_to_shared(smem.sk[stg])) +
                    static_cast<U32>((has_r0 ? r0 : 0) * 128 + g_col * 4);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const U32 co = static_cast<U32>((half * 4 + g_col) * 8);
                    U32 g0_u[4];
                    U32 raw0[4]{};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int tj = half * 4 + j;
                        const int ob = tj * 4;
                        const U32 g_addr = g_row_base + static_cast<U32>((row_grp ^ tj) << 4);
                        const U32 gv = has_r0 ? lds_u32(g_addr) : 0U;
                        g0_u[j] = fast_gate_mul_bf2(o[ob + 0], o[ob + 1], gv, raw0[j]);
                    }
                    const Sz nr0 = static_cast<Sz>(static_cast<U32>(r0) * w32 + co);
                    if constexpr (kWriteRaw) {
                        st_row_quad(raw_base, nr0, has_r0, g_col, raw0);
                    }
                    st_row_quad(og_base, nr0, has_r0, g_col, g0_u);

                    if (warp_lt2()) {
                        U32 g1_u[4];
                        U32 raw1[4]{};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int tj = half * 4 + j;
                            const int ob = tj * 4;
                            const U32 g_addr = g_row_base + static_cast<U32>((row_grp ^ tj) << 4);
                            const U32 gv = lds_u32(g_addr + 1024U);
                            g1_u[j] = fast_gate_mul_bf2(o[ob + 2], o[ob + 3], gv, raw1[j]);
                        }
                        const Sz nr1 = static_cast<Sz>(static_cast<U32>(r1) * w32 + co);
                        if constexpr (kWriteRaw) {
                            st_row_quad(raw_base, nr1, true, g_col, raw1);
                        }
                        st_row_quad(og_base, nr1, true, g_col, g1_u);
                    }
                }
            }
        }
    }
    pdl_trigger();
}

}  // namespace

cudaError_t launch_v72_attn_g1_fused_qk_graph_fwd_gh200_impl(
    int num_edges,
    dim3 grid,
    const AttnG1FusedQkGraphConfig& cfg,
    const AttnG1FusedQkGraphFwdGh200Views& v,
    cudaStream_t stream
) noexcept {
    using attn_graph_launch_detail::FwdKernelFn;
    const FwdKernelFn f_false_16 = v72_attn_g1_fused_qk_graph_fwd_gh200_kernel<false, kEdges>;
    const FwdKernelFn f_true_16 = v72_attn_g1_fused_qk_graph_fwd_gh200_kernel<true, kEdges>;
    const FwdKernelFn f_false_24 =
        v72_attn_g1_fused_qk_graph_fwd_gh200_kernel<false, kEdgesDirected>;
    const FwdKernelFn f_true_24 = v72_attn_g1_fused_qk_graph_fwd_gh200_kernel<true, kEdgesDirected>;
    return attn_graph_launch_detail::launch_fwd_edges_attn_graph(
        num_edges,
        grid,
        cfg,
        v,
        stream,
        f_false_16,
        f_true_16,
        f_false_24,
        f_true_24
    );
}

}  // namespace hydra3::v72::gh200
