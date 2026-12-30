#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "v71/arch/h100/detail/attn_g1_fused_qk_common.cuh"
#include "v71/arch/h100/detail/h100_env.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace h100_fused_qk;

// 2-stage inter-batch K/V async staging (20,480 B) + pinned gamma & health (560 B) = 21,120 B
// user -> 22,144 B incl. 1 KiB Hopper reserve (9 * 22,144 B = 199,296 B <= 196 KiB).
struct alignas(128) AttnFwdFusedQkSmem {
    Bf16 sk[2][kSmemRows * kD], sv[2][kSmemRows * kD];
    float s_qg[kD], s_kg[kD], s_health[kWarps][4];
};

static_assert(sizeof(Bf16Alias) == static_cast<Sz>(kSmemRows * kD) * sizeof(Bf16));
static_assert(sizeof(AttnFwdFusedQkSmem) <= 22528U);

// Loads raw Q from global [BT, 4W], computes 4-lane quad RMSNorm in registers, emits q_rstd_out,
// and quad-transposes normalized BF16 straight into FragA qa (zero SMEM for Q in Forward).
__device__ __forceinline__ void load_q_norm_global(
    FragA& qa,
    const AttnG1FusedQkFwdViews& v,
    const float* s_qg,
    const BatchLayout& hl,
    int h,
    const AttnG1FusedQkConfig& cfg
) {
    const int tid = static_cast<int>(threadIdx.x), ln = tid & 31, gc = ln & 3;
    const int r0 = (tid >> 5) * 16 + (ln >> 2), r1 = r0 + 8;
    const Bf16* q_base = v.qgkv_bf16 + hl.qo;
    const U32 qs32 = static_cast<U32>(hl.qs);
    const U32 c0 = static_cast<U32>(gc * 8), c1 = static_cast<U32>((4 + gc) * 8);
    const U32 p0 = static_cast<U32>(r0) * qs32, p1 = static_cast<U32>(r1) * qs32;
    const uint4 q00 = (r0 < kS) ? *reinterpret_cast<const uint4*>(q_base + p0 + c0) : uint4{};
    const uint4 q01 = (r0 < kS) ? *reinterpret_cast<const uint4*>(q_base + p0 + c1) : uint4{};
    const uint4 q10 = (r1 < kS) ? *reinterpret_cast<const uint4*>(q_base + p1 + c0) : uint4{};
    const uint4 q11 = (r1 < kS) ? *reinterpret_cast<const uint4*>(q_base + p1 + c1) : uint4{};

    const float sq0 = shfl_sum<2>(bf8_sq(q00) + bf8_sq(q01));
    const float sq1 = shfl_sum<2>(bf8_sq(q10) + bf8_sq(q11));
    const float rs0 = (r0 < kS) ? rsqrtf(sq0 * kInvD + cfg.rms_eps) : 0.0F;
    const float rs1 = (r1 < kS) ? rsqrtf(sq1 * kInvD + cfg.rms_eps) : 0.0F;
    if (v.q_rstd_out != nullptr) {
        if (gc == 0) {
            st_if(r0 < kS, v.q_rstd_out, (hl.bt + sz(r0)) * sz(cfg.heads) + sz(h), rs0);
            st_if(r1 < kS, v.q_rstd_out, (hl.bt + sz(r1)) * sz(cfg.heads) + sz(h), rs1);
        }
    }
    const auto* g4 = reinterpret_cast<const float4*>(s_qg);
    {
        const float4 g0 = g4[gc * 2], g1 = g4[gc * 2 + 1];
        quad_to_frag_a(qa, 0, gc, scale_bf8(q00, rs0, g0, g1), scale_bf8(q10, rs1, g0, g1));
    }
    {
        const float4 g0 = g4[(4 + gc) * 2], g1 = g4[(4 + gc) * 2 + 1];
        quad_to_frag_a(qa, 2, gc, scale_bf8(q01, rs0, g0, g1), scale_bf8(q11, rs1, g0, g1));
    }
}

// Persistent Hopper fused QK-RMSNorm + FlashAttn-G1 forward (T=39, HD=64):
// 9 CTAs/SM (REG <= 72, STACK: 0), vector STG.E.128 stores, 0-reg L1 prefetches for G & next Q,
// 2-stage inter-batch cp.async.cg.L2::256B prefetch, and 1-step gemm_pv || fsig pipelining.
template <bool kWriteRaw, bool kComputeHealth>
__global__ __launch_bounds__(kThreads, kFwdMinBlocks) void v71_attn_g1_fused_qk_fwd_h100_kernel(
    AttnG1FusedQkConfig cfg,
    AttnG1FusedQkFwdViews v
) {
    __shared__ AttnFwdFusedQkSmem smem;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int g_col = lane & 3, r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    const int h = static_cast<int>(blockIdx.y), b0 = static_cast<int>(blockIdx.x);
    const int b_stride = static_cast<int>(gridDim.x);

    load_gamma_smem(smem.s_qg, smem.s_kg, v.q_gamma, v.k_gamma, sz(h) * sz(kD));
    if (b0 < cfg.batch) {
        const BatchLayout hl0 = make_layout(b0, h, cfg.heads);
        load_mat_async(smem.sk[0], v.qgkv_bf16, hl0.ko, hl0.qs);
        load_mat_async(smem.sv[0], v.qgkv_bf16, hl0.vo, hl0.qs);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    __syncthreads();

    const float sc_l2 = cfg.scale * kLog2E;
    float hs[4]{};

    int stg = 0;
    for (int b = b0; b < cfg.batch; b += b_stride, stg ^= 1) {
        FragA qa;
        {
            const BatchLayout hl = make_layout(b, h, cfg.heads);
            load_q_norm_global(qa, v, smem.s_qg, hl, h, cfg);
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();

            Bf16* sk_cur = smem.sk[stg];
            const RstdOut kro{nullptr, v.k_rstd_out, hl.bt, h, cfg.heads};
            norm_smem<true, false>(sk_cur, sk_cur, kro, smem.s_kg, false, cfg.rms_eps);
            if (b + b_stride < cfg.batch) {
                const BatchLayout hn = make_layout(b + b_stride, h, cfg.heads);
                load_mat_async(smem.sk[stg ^ 1], v.qgkv_bf16, hn.ko, hn.qs);
                load_mat_async(smem.sv[stg ^ 1], v.qgkv_bf16, hn.vo, hn.qs);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            __syncthreads();

            prefetch_row_l1(v.qgkv_bf16, hl.go, hl.qs, r0, r1, g_col);
        }

        FragP pa;
        {
            const Bf16* sk_cur = smem.sk[stg];
            float s[kNTiles][4], mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
            for (int t = 0; t < kNTiles; ++t) {
                gemm_nt(s[t], qa, sk_cur, t);
                s[t][0] *= sc_l2;
                s[t][2] *= sc_l2;
                if (t < kNTiles - 1) {
                    s[t][1] *= sc_l2;
                    s[t][3] *= sc_l2;
                } else {
                    s[t][1] = (g_col < 3) ? (s[t][1] * sc_l2) : -INFINITY;
                    s[t][3] = (g_col < 3) ? (s[t][3] * sc_l2) : -INFINITY;
                }
                mx0 = fmaxf(mx0, fmaxf(s[t][0], s[t][1]));
                mx1 = fmaxf(mx1, fmaxf(s[t][2], s[t][3]));
            }
            mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 2));

            float sum0 = 0.0F, sum1 = 0.0F;
#pragma unroll
            for (int t = 0; t < kNTiles; ++t) {
                s[t][0] = fast_exp2f(s[t][0] - mx0);
                s[t][1] = fast_exp2f(s[t][1] - mx0);
                s[t][2] = fast_exp2f(s[t][2] - mx1);
                s[t][3] = fast_exp2f(s[t][3] - mx1);
                sum0 += s[t][0] + s[t][1];
                sum1 += s[t][2] + s[t][3];
            }
            sum0 = shfl_sum<2>(sum0);
            sum1 = shfl_sum<2>(sum1);
            if (v.lse_out != nullptr) {
                if (g_col == 0) {
                    const Sz lo = sz(b * cfg.heads + h) * sz(kS);
                    st_if(r0 < kS, v.lse_out, lo + sz(r0), fmaf(mx0, kLn2, logf(sum0)));
                    st_if(r1 < kS, v.lse_out, lo + sz(r1), fmaf(mx1, kLn2, logf(sum1)));
                }
            }

            const float inv0 = fast_rcpf(sum0), inv1 = fast_rcpf(sum1);
#pragma unroll
            for (int kk = 0; kk < kPSteps; ++kk) {
                const int t0 = kk * 2, t1 = t0 + 1;
                pa[kk].x = pack_bf16x2(s[t0][0] * inv0, s[t0][1] * inv0);
                pa[kk].y = pack_bf16x2(s[t0][2] * inv1, s[t0][3] * inv1);
                pa[kk].z = (t1 < kNTiles) ? pack_bf16x2(s[t1][0] * inv0, s[t1][1] * inv0) : 0U;
                pa[kk].w = (t1 < kNTiles) ? pack_bf16x2(s[t1][2] * inv1, s[t1][3] * inv1) : 0U;
            }
        }

        {
            const BatchLayout hl = make_layout(b, h, cfg.heads);
            auto apply_row = [&](int r, float o0, float o1, U32 gp, U32& raw_u) -> U32 {
                if (r >= kS) {
                    if constexpr (kWriteRaw) {
                        raw_u = 0U;
                    }
                    return 0U;
                }
                if constexpr (kWriteRaw) {
                    raw_u = pack_bf16x2(o0, o1);
                }
                const float2 gz = u2f2(gp);
                const float g0 = fsig<true>(gz.x), g1 = fsig<true>(gz.y);
                if constexpr (kComputeHealth) {
                    hs[0] += g0 + g1;
                    hs[1] = fmaf(g0, g0, fmaf(g1, g1, hs[1]));
                    hs[2] += ((g0 < 0.05F) ? 1.0F : 0.0F) + ((g1 < 0.05F) ? 1.0F : 0.0F);
                    hs[3] += ((g0 > 0.95F) ? 1.0F : 0.0F) + ((g1 > 0.95F) ? 1.0F : 0.0F);
                }
                return pack_bf16x2(o0 * g0, o1 * g1);
            };

            const Bf16* sv_cur = smem.sv[stg];
            const Bf16* g_base = v.qgkv_bf16 + hl.go;
            Bf16* og_base = v.out_gated_bf16 + hl.no;
            Bf16* raw_base = kWriteRaw ? (v.attn_raw_bf16_out + hl.no) : nullptr;
            const U32 qs32 = static_cast<U32>(hl.qs), w32 = static_cast<U32>(hl.w);
#pragma unroll 1
            for (int half = 0; half < kOTiles / 4; ++half) {
                const U32 co = static_cast<U32>((half * 4 + g_col) * 8);
                const uint4 gv0 = (r0 < kS)
                    ? *reinterpret_cast<const uint4*>(g_base + static_cast<U32>(r0) * qs32 + co)
                    : uint4{};
                const uint4 gv1 = (r1 < kS)
                    ? *reinterpret_cast<const uint4*>(g_base + static_cast<U32>(r1) * qs32 + co)
                    : uint4{};
                U32 g0_u[4] = {gv0.x, gv0.y, gv0.z, gv0.w}, g1_u[4] = {gv1.x, gv1.y, gv1.z, gv1.w};
                transpose_4x4_u32_quad(g_col, g0_u[0], g0_u[1], g0_u[2], g0_u[3]);
                transpose_4x4_u32_quad(g_col, g1_u[0], g1_u[1], g1_u[2], g1_u[3]);

                U32 raw0[4], raw1[4];
                if constexpr (kWriteRaw) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float o_cur[4];
                        gemm_pv(o_cur, pa, sv_cur, half * 4 + j);
                        g0_u[j] = apply_row(r0, o_cur[0], o_cur[1], g0_u[j], raw0[j]);
                        g1_u[j] = apply_row(r1, o_cur[2], o_cur[3], g1_u[j], raw1[j]);
                    }
                } else {
                    float o_cur[4];
                    gemm_pv(o_cur, pa, sv_cur, half * 4);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float o_nxt[4];
                        if (j < 3) {
                            gemm_pv(o_nxt, pa, sv_cur, half * 4 + j + 1);
                        }
                        g0_u[j] = apply_row(r0, o_cur[0], o_cur[1], g0_u[j], raw0[j]);
                        g1_u[j] = apply_row(r1, o_cur[2], o_cur[3], g1_u[j], raw1[j]);
                        if (j < 3) {
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                o_cur[k] = o_nxt[k];
                            }
                        }
                    }
                }
                const Sz nr0 = static_cast<Sz>(static_cast<U32>(r0) * w32 + co);
                const Sz nr1 = static_cast<Sz>(static_cast<U32>(r1) * w32 + co);
                const int3 rc = make_int3(r0, r1, g_col);
                if constexpr (kWriteRaw) {
                    st_quad(raw_base, nr0, nr1, rc, raw0, raw1);
                } else {
                    (void)raw0;
                    (void)raw1;
                }
                st_quad(og_base, nr0, nr1, rc, g0_u, g1_u);
            }
        }
        if (b + b_stride < cfg.batch) {
            const BatchLayout hn = make_layout(b + b_stride, h, cfg.heads);
            prefetch_row_l1(v.qgkv_bf16, hn.qo, hn.qs, r0, r1, g_col);
        }
    }

    if constexpr (kComputeHealth) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            hs[m] = shfl_sum<16>(hs[m]);
            st_if(lane == 0, smem.s_health[warp], sz(m), hs[m]);
        }
        __syncthreads();
        if (tid < 4) {
            const float tot = smem.s_health[0][tid] + smem.s_health[1][tid] + smem.s_health[2][tid];
            if (tot != 0.0F) {
                atomicAdd(v.g1_head_stats + h * 4 + tid, tot);
            }
        }
    } else {
        (void)hs;
    }
}

void ensure_h100_fused_qk_fwd_smem_carveout(cudaStream_t s) noexcept {
    static std::atomic<std::uint64_t> done_mask{0ULL};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return;
    }
    const std::uint64_t bit = std::uint64_t{1U} << static_cast<unsigned int>(dev);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if ((done_mask.load(std::memory_order_relaxed) & bit) == 0ULL &&
        cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
        constexpr auto kAttr = cudaFuncAttributePreferredSharedMemoryCarveout;
        // 80% on Hopper maps to the 196 KiB SMEM / 60 KiB L1 partition (fits 9-CTA Fwd
        // 199.3 KiB <= 200.7 KiB while preserving 60 KiB L1 for G/Q).
        const int carveout = detail::query_cur_is_hopper() ? 80 : 100;
        (void)cudaFuncSetAttribute(
            v71_attn_g1_fused_qk_fwd_h100_kernel<false, false>,
            kAttr,
            carveout
        );
        (void)cudaFuncSetAttribute(
            v71_attn_g1_fused_qk_fwd_h100_kernel<false, true>,
            kAttr,
            carveout
        );
        (void)cudaFuncSetAttribute(
            v71_attn_g1_fused_qk_fwd_h100_kernel<true, false>,
            kAttr,
            carveout
        );
        (void)
            cudaFuncSetAttribute(v71_attn_g1_fused_qk_fwd_h100_kernel<true, true>, kAttr, carveout);
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

}  // namespace

bool try_launch_v71_attn_g1_fused_qk_fwd_h100(
    const AttnG1FusedQkConfig& cfg,
    const AttnG1FusedQkFwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.seq_len != kS || cfg.head_dim != kD || cfg.heads <= 0 ||
        v.qgkv_bf16 == nullptr || v.out_gated_bf16 == nullptr || !al16(v.qgkv_bf16) ||
        !al16(v.out_gated_bf16) || !al16(v.attn_raw_bf16_out) || !al16(v.q_gamma) ||
        !al16(v.k_gamma)) {
        return false;
    }
    ensure_h100_fused_qk_fwd_smem_carveout(stream);
    const int occ = detail::query_cur_is_hopper() ? 9 : 6;
    const dim3 grid =
        make_balanced_persistent_grid(cfg.batch, cfg.heads, occ, detail::query_cur_sm_count());
    const bool write_raw = (v.attn_raw_bf16_out != nullptr);
    const bool health = cfg.compute_health && (v.g1_head_stats != nullptr);
    if (write_raw) {
        if (health) {
            v71_attn_g1_fused_qk_fwd_h100_kernel<true, true>
                <<<grid, kThreads, 0U, stream>>>(cfg, v);
        } else {
            v71_attn_g1_fused_qk_fwd_h100_kernel<true, false>
                <<<grid, kThreads, 0U, stream>>>(cfg, v);
        }
    } else {
        if (health) {
            v71_attn_g1_fused_qk_fwd_h100_kernel<false, true>
                <<<grid, kThreads, 0U, stream>>>(cfg, v);
        } else {
            v71_attn_g1_fused_qk_fwd_h100_kernel<false, false>
                <<<grid, kThreads, 0U, stream>>>(cfg, v);
        }
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

}  // namespace hydra3::v71::kernels
