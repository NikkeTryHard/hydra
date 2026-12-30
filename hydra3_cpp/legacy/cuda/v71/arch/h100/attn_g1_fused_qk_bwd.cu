#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "detail/v71_vec4_common.cuh"
#include "hydra3/v71/arch/h100_opt.cuh"
#include "v71/arch/h100/detail/attn_g1_fused_qk_bwd_helpers.cuh"
#include "v71/arch/h100/detail/attn_g1_fused_qk_common.cuh"
#include "v71/arch/h100/detail/h100_env.cuh"
#include "v71/arch/h100/detail/h100_ptx.cuh"

namespace hydra3::v71::kernels {

namespace {

using namespace h100_fused_qk;
using detail::f4_add;

// Conflict-free 6-slot rotating ring backward SMEM (32,000 B user -> 33,024 B incl. 1 KiB
// Hopper reserve; 6 * 33,024 B = 198,144 B <= 196 KiB -> full 6 CTAs/SM + 60 KiB L1):
//   s_ring[5] (25,600 B): 5 rotating slots per batch with ring_base = (ring_base + 3) % 5:
//     +0 = K_raw | +1 = Q_raw -> Q_norm (in-place end of Phase 4) | +2 = K_norm -> dS
//     +3 = dO_raw -> next K_raw (cp.async end of Phase 3)
//     +4 = P      -> next Q_raw (cp.async end of Phase 3)
//   s_v       ( 5,120 B): fixed V slot -> next V (cp.async end of Phase 3, untouched Ph 4-5)
//   CTA epilogue reuses s_ring[0] as float[2][kWarps][kD] (1,536 B) after batch loop exits.
struct alignas(128) AttnBwdFusedQkSmem {
    union {
        Bf16Alias s_ring[kRingSlots];
        float s_epilog[2][kWarps][kD];
    };

    Bf16Alias s_v;
    float s_qg[kD], s_kg[kD];
    float s_q_rstd[2][kSmemRows], s_k_rstd[2][kSmemRows];
    int s_b_nxt;
};

static_assert(sizeof(AttnBwdFusedQkSmem) <= 32000U);

// Persistent Hopper fused QK-RMSNorm + FlashAttn-G1 backward (T=39, HD=64):
// 6-slot rotating ring SMEM (33,024 B incl. 1 KiB reserve -> 6 CTAs/SM + 60 KiB L1 on Hopper),
// full inter-batch cp.async prefetch of K_raw/Q_raw/V(b_nxt) overlapping Phases 4-5,
// in-register 4-lane QK-RMSNorm backward (0 FP32 SMEM, 0 ATOMS), vector STG.E.128 stores,
// 6 __syncthreads()/batch, optional DF1b recompute, and optional CUDA-Graph-safe work-stealing.
template <bool kRecomputeAttnRaw>
__global__ __launch_bounds__(kThreads, kBwdMinBlocks) void v71_attn_g1_fused_qk_bwd_h100_kernel(
    AttnG1FusedQkConfig cfg,
    AttnG1FusedQkBwdViews v
) {
    __shared__ AttnBwdFusedQkSmem smem;
    load_gamma_smem(
        smem.s_qg,
        smem.s_kg,
        v.q_gamma,
        v.k_gamma,
        sz(static_cast<int>(blockIdx.y)) * sz(kD)
    );

    int b = static_cast<int>(blockIdx.x);
    if (v.work_ctr != nullptr) {
        if (threadIdx.x == 0U) {
            smem.s_b_nxt = static_cast<int>(atomicAdd(&v.work_ctr[blockIdx.y], 1U));
        }
        __syncthreads();
        b = smem.s_b_nxt;
    }

    if (b < cfg.batch) {
        const BatchLayout hl0 = make_layout(b, static_cast<int>(blockIdx.y), cfg.heads);
        load_mat_async(smem.s_ring[0].mat, v.qgkv_bf16, hl0.ko, hl0.qs);
        load_mat_async(smem.s_ring[1].mat, v.qgkv_bf16, hl0.qo, hl0.qs);
        load_mat_async(smem.s_v.mat, v.qgkv_bf16, hl0.vo, hl0.qs);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    auto ring_ptr = [&](int base, int off) -> Bf16Alias* {
        int idx = base + off;
        if (idx >= kRingSlots) {
            idx -= kRingSlots;
        }
        return &smem.s_ring[idx];
    };

    float reg_dqg0 = 0.0F, reg_dqg1 = 0.0F, reg_dkg0 = 0.0F, reg_dkg1 = 0.0F;
    int ring_base = 0, stg = 0;

    while (b < cfg.batch) {
        const int h = static_cast<int>(blockIdx.y);
        float lse0 = 0.0F, lse1 = 0.0F;
        {
            const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, g_col = lane & 3;
            const int r0 = (tid >> 5) * 16 + (lane >> 2), r1 = r0 + 8;
            const BatchLayout hl = make_layout(b, h, cfg.heads);
            float* s_qrs = smem.s_q_rstd[stg];
            float* s_krs = smem.s_k_rstd[stg];

            // Prefetch G & d_out_gated into L1 ahead of consumption.
            prefetch_row_l1(v.qgkv_bf16, hl.go, hl.qs, r0, r1, g_col);
            prefetch_row_l1(v.d_out_gated_bf16, hl.no, hl.w, r0, r1, g_col);

            if (tid < kS) {
                const Sz rh = (hl.bt + sz(tid)) * sz(cfg.heads) + sz(h);
                if (v.q_rstd != nullptr) {
                    s_qrs[tid] = v.q_rstd[rh];
                }
                if (v.k_rstd != nullptr) {
                    s_krs[tid] = v.k_rstd[rh];
                }
            } else if (tid == kS) {
                s_qrs[kS] = 0.0F;
                s_krs[kS] = 0.0F;
            }
            lse0 = (r0 < kS) ? (v.lse[hl.lo + sz(r0)] * kLog2E) : 0.0F;
            lse1 = (r1 < kS) ? (v.lse[hl.lo + sz(r1)] * kLog2E) : 0.0F;
        }

        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        // Sync #1: K_raw/Q_raw/V(b) landed, rstd[stg] visible, prev batch Phase 5 done with
        // {s_kn_ds, s_do, s_p}.
        __syncthreads();

        // Phase 1a: K_raw -> K_norm (s_kn_ds) and Q_raw -> FragA fa.
        FragA fa;
        {
            const RstdOut kro{smem.s_k_rstd[stg], nullptr, 0U, 0, 1};
            const RstdOut qro{smem.s_q_rstd[stg], nullptr, 0U, 0, 1};
            norm_smem<true, true>(
                ring_ptr(ring_base, 0)->mat,
                ring_ptr(ring_base, 2)->mat,
                kro,
                smem.s_kg,
                v.k_rstd != nullptr,
                cfg.rms_eps
            );
            Bf16* s_q_raw = ring_ptr(ring_base, 1)->mat;
            if (v.q_rstd == nullptr) {
                norm_smem<false, false>(s_q_raw, nullptr, qro, nullptr, false, cfg.rms_eps);
                __syncwarp();
            }
            load_q_norm_smem(fa, s_q_raw, smem.s_q_rstd[stg], smem.s_qg);
        }
        // Sync #2: K_norm visible across warps.
        __syncthreads();

        // Phase 1b: P = exp2(Q_norm @ K_norm^T * scale - lse) -> FragP pa.
        FragP pa{};
        {
            const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, g_col = lane & 3;
            const int r0 = (tid >> 5) * 16 + (lane >> 2), r1 = r0 + 8;
            const Bf16* s_kn = ring_ptr(ring_base, 2)->mat;
            const float sc_l2 = cfg.scale * kLog2E;
            auto pack_p = [&](int t, const float s[4], U32& p0, U32& p1) {
                const int c0 = t * 8 + g_col * 2;
                const float q0 = (r0 < kS && c0 < kS) ? fast_exp2f(s[0] * sc_l2 - lse0) : 0.0F;
                const float q1 = (r0 < kS && c0 + 1 < kS) ? fast_exp2f(s[1] * sc_l2 - lse0) : 0.0F;
                const float q2 = (r1 < kS && c0 < kS) ? fast_exp2f(s[2] * sc_l2 - lse1) : 0.0F;
                const float q3 = (r1 < kS && c0 + 1 < kS) ? fast_exp2f(s[3] * sc_l2 - lse1) : 0.0F;
                p0 = pack_bf16x2(q0, q1);
                p1 = pack_bf16x2(q2, q3);
            };
            float s_cur[4], s_nxt[4];
            gemm_nt(s_cur, fa, s_kn, 0);
            gemm_nt(s_nxt, fa, s_kn, 1);
            pack_p(0, s_cur, pa[0].x, pa[0].y);
            gemm_nt(s_cur, fa, s_kn, 2);
            pack_p(1, s_nxt, pa[0].z, pa[0].w);
            gemm_nt(s_nxt, fa, s_kn, 3);
            pack_p(2, s_cur, pa[1].x, pa[1].y);
            gemm_nt(s_cur, fa, s_kn, 4);
            pack_p(3, s_nxt, pa[1].z, pa[1].w);
            pack_p(4, s_cur, pa[2].x, pa[2].y);
        }

        // Phase 1c: DF1b recompute (writes s_do via stmatrix + passes fa directly) OR stored-raw
        // bwd_gate -> intra-warp __syncwarp() -> load_a_frags (s_do synced cross-warp at Sync #3).
        float d_i0 = 0.0F, d_i1 = 0.0F;
        {
            const BatchLayout hl = make_layout(b, h, cfg.heads);
            Bf16* s_do = ring_ptr(ring_base, 3)->mat;
            if constexpr (kRecomputeAttnRaw) {
                bwd_recompute_gate(s_do, fa, smem.s_v.mat, pa, v, hl, d_i0, d_i1);
            } else {
                bwd_gate(s_do, v, hl, d_i0, d_i1);
                __syncwarp();
                load_a_frags(fa, s_do);
            }
        }

        // Phase 2: 1-step pipelined dP = dO_raw(fa) @ V^T -> dS = P * (dP - D_i) * scale -> dsa.
        FragP dsa{};
        {
            const float sc = cfg.scale;
            const Bf16* s_v = smem.s_v.mat;
            auto pack_ds = [&](const float dp[4], U32 p0, U32 p1, U32& ds0, U32& ds1) {
                const float2 f0 = u2f2(p0), f1 = u2f2(p1);
                ds0 = pack_bf16x2(f0.x * (dp[0] - d_i0) * sc, f0.y * (dp[1] - d_i0) * sc);
                ds1 = pack_bf16x2(f1.x * (dp[2] - d_i1) * sc, f1.y * (dp[3] - d_i1) * sc);
            };
            float dp_cur[4], dp_nxt[4];
            gemm_nt(dp_cur, fa, s_v, 0);
            gemm_nt(dp_nxt, fa, s_v, 1);
            pack_ds(dp_cur, pa[0].x, pa[0].y, dsa[0].x, dsa[0].y);
            gemm_nt(dp_cur, fa, s_v, 2);
            pack_ds(dp_nxt, pa[0].z, pa[0].w, dsa[0].z, dsa[0].w);
            gemm_nt(dp_nxt, fa, s_v, 3);
            pack_ds(dp_cur, pa[1].x, pa[1].y, dsa[1].x, dsa[1].y);
            gemm_nt(dp_cur, fa, s_v, 4);
            pack_ds(dp_nxt, pa[1].z, pa[1].w, dsa[1].z, dsa[1].w);
            pack_ds(dp_cur, pa[2].x, pa[2].y, dsa[2].x, dsa[2].y);
        }

        // Stage P into untouched s_p slot (pa dies immediately; zero pre-sync needed).
        store_p(ring_ptr(ring_base, 4)->pmat, pa);
        // Sync #3: s_p and s_do visible across warps; all warps done reading s_v.
        __syncthreads();

        // Phase 3: dV = P^T @ dO_raw -> global STG.E.128.
        {
            FragP a_tr;
            load_tr_p(a_tr, ring_ptr(ring_base, 4)->pmat);
            const BatchLayout hl = make_layout(b, h, cfg.heads);
            mma_store_bf16(ring_ptr(ring_base, 3)->mat, a_tr, v.dqgkv_bf16_out, hl.vo, hl.qs);
        }

        if (v.work_ctr != nullptr && threadIdx.x == 0U) {
            smem.s_b_nxt = static_cast<int>(atomicAdd(&v.work_ctr[h], 1U));
        }
        // Sync #4: all warps done reading s_do and s_p; smem.s_b_nxt broadcast visible.
        __syncthreads();

        // Full inter-batch cp.async prefetch of K_raw/Q_raw/V(b_nxt) into dead {s_do, s_p, s_v},
        // overlapping ALL of Phase 4 (dQ) and Phase 5 (dK)!
        {
            const int b_nxt =
                (v.work_ctr != nullptr) ? smem.s_b_nxt : (b + static_cast<int>(gridDim.x));
            if (b_nxt < cfg.batch) {
                const BatchLayout hn = make_layout(b_nxt, h, cfg.heads);
                load_mat_async(ring_ptr(ring_base, 3)->mat, v.qgkv_bf16, hn.ko, hn.qs);
                load_mat_async(ring_ptr(ring_base, 4)->mat, v.qgkv_bf16, hn.qo, hn.qs);
                load_mat_async(smem.s_v.mat, v.qgkv_bf16, hn.vo, hn.qs);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
        }

        // Phase 4: fused in-register dQ = QK-RMSNorm_bwd(dS @ K_norm), Sync #5 + store_p(dS)
        // between Pass 1 and Pass 2 (dsa dies), then in-place Q_raw -> Q_norm in s_q_raw.
        {
            Bf16Alias* s_kn_ds = ring_ptr(ring_base, 2);
            Bf16* s_q_raw = ring_ptr(ring_base, 1)->mat;
            const QkNormBwdArgs dq_args{
                s_kn_ds,
                s_q_raw,
                smem.s_q_rstd[stg],
                smem.s_qg,
                v.dqgkv_bf16_out,
                b,
                h,
                cfg.heads,
                v.dq_gamma_out != nullptr
            };
            mma_bwd_qk_norm_reg<true, false>(dsa, dq_args, reg_dqg0, reg_dqg1);
            __syncwarp();
            const RstdOut qro{smem.s_q_rstd[stg], nullptr, 0U, 0, 1};
            norm_smem<true, true>(s_q_raw, s_q_raw, qro, smem.s_qg, true, cfg.rms_eps);
        }
        // Sync #6: dS (s_kn_ds) and Q_norm (s_q_raw) visible across warps for Phase 5.
        __syncthreads();

        // Phase 5: fused in-register dK = QK-RMSNorm_bwd(dS^T @ Q_norm); zero SMEM writes.
        {
            FragP a_tr;
            load_tr_p(a_tr, ring_ptr(ring_base, 2)->pmat);
            const QkNormBwdArgs dk_args{
                ring_ptr(ring_base, 1),
                ring_ptr(ring_base, 0)->mat,
                smem.s_k_rstd[stg],
                smem.s_kg,
                v.dqgkv_bf16_out,
                b,
                h,
                cfg.heads,
                v.dk_gamma_out != nullptr
            };
            mma_bwd_qk_norm_reg<false, true>(a_tr, dk_args, reg_dkg0, reg_dkg1);
        }

        b = (v.work_ctr != nullptr) ? smem.s_b_nxt : (b + static_cast<int>(gridDim.x));
        ring_base += 3;
        if (ring_base >= kRingSlots) {
            ring_base -= kRingSlots;
        }
        stg ^= 1;
    }

    // CTA Epilogue: reduce per-warp dgamma in dead s_ring[0] -> 1x red.global.v4.f32 per head
    // (warp-2 tids 80..95 + asm barrier prevent ptxas from hoisting ho + i*4 above the loop).
    if (v.dq_gamma_out != nullptr || v.dk_gamma_out != nullptr) {
        const int etid = static_cast<int>(threadIdx.x);
        __syncthreads();
        reinterpret_cast<float2*>(smem.s_epilog[0][etid >> 5])[etid & 31] =
            make_float2(reg_dqg0, reg_dqg1);
        reinterpret_cast<float2*>(smem.s_epilog[1][etid >> 5])[etid & 31] =
            make_float2(reg_dkg0, reg_dkg1);
        __syncthreads();
        int i = etid - (kThreads - kD / 4);
        if (i >= 0) {
            asm volatile("" : "+r"(i));
            const Sz off = sz(static_cast<int>(blockIdx.y)) * sz(kD) + sz(i * 4);
            if (v.dq_gamma_out != nullptr) {
                const float4 w0 = reinterpret_cast<const float4*>(smem.s_epilog[0][0])[i];
                const float4 w1 = reinterpret_cast<const float4*>(smem.s_epilog[0][1])[i];
                const float4 w2 = reinterpret_cast<const float4*>(smem.s_epilog[0][2])[i];
                const float4 tot = f4_add(f4_add(w0, w1), w2);
                h100_ptx::red_global_add_v4_f32(v.dq_gamma_out + off, tot.x, tot.y, tot.z, tot.w);
            }
            if (v.dk_gamma_out != nullptr) {
                const float4 w0 = reinterpret_cast<const float4*>(smem.s_epilog[1][0])[i];
                const float4 w1 = reinterpret_cast<const float4*>(smem.s_epilog[1][1])[i];
                const float4 w2 = reinterpret_cast<const float4*>(smem.s_epilog[1][2])[i];
                const float4 tot = f4_add(f4_add(w0, w1), w2);
                h100_ptx::red_global_add_v4_f32(v.dk_gamma_out + off, tot.x, tot.y, tot.z, tot.w);
            }
        }
    }

    // CUDA-Graph-safe self-reset of per-head dynamic work-stealing counters by last exiting CTA.
    if (v.work_ctr != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0U) {
            const int eh = static_cast<int>(blockIdx.y);
            __threadfence();
            if (atomicAdd(&v.work_ctr[cfg.heads + eh], 1U) == static_cast<U32>(gridDim.x - 1U)) {
                v.work_ctr[eh] = 0U;
                v.work_ctr[cfg.heads + eh] = 0U;
            }
        }
    }
}

void ensure_h100_fused_qk_bwd_smem_carveout(cudaStream_t s) noexcept {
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
        // 80% on Hopper maps to the 196 KiB SMEM / 60 KiB L1 partition (fits 6-CTA Bwd
        // 198.1 KiB <= 200.7 KiB while preserving 60 KiB L1 for G/dO).
        const int carveout = detail::query_cur_is_hopper() ? 80 : 100;
        (void)cudaFuncSetAttribute(v71_attn_g1_fused_qk_bwd_h100_kernel<false>, kAttr, carveout);
        (void)cudaFuncSetAttribute(v71_attn_g1_fused_qk_bwd_h100_kernel<true>, kAttr, carveout);
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

}  // namespace

bool try_launch_v71_attn_g1_fused_qk_bwd_h100(
    const AttnG1FusedQkConfig& cfg,
    const AttnG1FusedQkBwdViews& v,
    cudaStream_t stream
) {
    if (cfg.batch <= 0 || cfg.seq_len != kS || cfg.head_dim != kD || cfg.heads <= 0 ||
        v.qgkv_bf16 == nullptr || v.d_out_gated_bf16 == nullptr || v.lse == nullptr ||
        v.dqgkv_bf16_out == nullptr || !al16(v.qgkv_bf16) || !al16(v.attn_raw_bf16) ||
        !al16(v.d_out_gated_bf16) || !al16(v.dqgkv_bf16_out) || !al16(v.q_gamma) ||
        !al16(v.k_gamma) || !al16(v.dq_gamma_out) || !al16(v.dk_gamma_out)) {
        return false;
    }
    ensure_h100_fused_qk_bwd_smem_carveout(stream);
    const int occ = detail::query_cur_is_hopper() ? 6 : 4;
    const dim3 grid =
        make_balanced_persistent_grid(cfg.batch, cfg.heads, occ, detail::query_cur_bwd_sm_count());
    if (v.attn_raw_bf16 == nullptr) {
        v71_attn_g1_fused_qk_bwd_h100_kernel<true><<<grid, kThreads, 0U, stream>>>(cfg, v);
    } else {
        v71_attn_g1_fused_qk_bwd_h100_kernel<false><<<grid, kThreads, 0U, stream>>>(cfg, v);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

}  // namespace hydra3::v71::kernels
