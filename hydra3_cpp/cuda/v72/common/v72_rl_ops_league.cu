#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/shared/simbav2_hlgauss.cuh"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v72_wave4_ops.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/token_wire.hpp"
#include "v72/runtime/v72_terminal_critic.cuh"
#include "v72_rl_ops_detail.cuh"

namespace hydra3::v72 {
using namespace rl_ops_detail;

// Zero-copy trailing-slice opponent candidate packer (8 warps/CTA = 1 warp/lane, STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_league_slice_pack_cands_kernel(
    RlLeagueSlicePackArgs a
) {
    __shared__ U32 s_lc[8];
    __shared__ U32 s_base;

    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int sg = static_cast<int>(blockIdx.x) * 8 + warp_in_blk;
    const bool active = (sg < a.slice_len);
    const int g = a.slice_start + sg;
    const U32 lc = active ? static_cast<U32>(a.lc_in[g]) : 0U;

    if (lane == 0) {
        s_lc[warp_in_blk] = lc;
    }
    __syncthreads();
    if (threadIdx.x == 0U) {
        U32 sum = 0U;
        for (int w = 0; w < 8; ++w) {
            const U32 v = s_lc[w];
            s_lc[w] = sum;
            sum += v;
        }
        s_base = (sum > 0U) ? atomicAdd(a.d_tc_opp_out, sum) : 0U;
    }
    __syncthreads();
    if (!active) {
        return;
    }

    U32 dst_off = 0U;
    if (lc > 0U) {
        dst_off = s_base + s_lc[warp_in_blk];
        if (dst_off > a.opp_cap_cands) {
            dst_off = a.opp_cap_cands;
        }
    }
    if (lane == 0) {
        a.opp_offsets_out[sg] = dst_off;
    }

    const U32 avail = (dst_off < a.opp_cap_cands) ? (a.opp_cap_cands - dst_off) : 0U;
    const U32 copy_lc = (lc < avail) ? lc : avail;
    if (copy_lc == 0U) {
        return;
    }

    const U32 src_off = a.offsets_in[g];
    const std::int8_t* const src_d = a.desc_compact_in + static_cast<Sz>(src_off) * 16U;
    std::int8_t* const dst_d = a.opp_desc_out + static_cast<Sz>(dst_off) * 16U;
    const std::uintptr_t da = reinterpret_cast<std::uintptr_t>(dst_d);
    const std::uintptr_t sa = reinterpret_cast<std::uintptr_t>(src_d);
    if (((da | sa) & static_cast<std::uintptr_t>(15U)) == 0U) {
        const auto* const s4 = reinterpret_cast<const uint4*>(src_d);
        auto* const d4 = reinterpret_cast<uint4*>(dst_d);
        for (U32 k = static_cast<U32>(lane); k < copy_lc; k += 32U) {
            d4[k] = s4[k];
        }
    } else {
        const U32 n_b = copy_lc * 16U;
        for (U32 i = static_cast<U32>(lane); i < n_b; i += 32U) {
            dst_d[i] = src_d[i];
        }
    }

    if (a.cand_feat_in != nullptr && a.opp_cand_feat_out != nullptr) {
        const std::uint16_t* const src_cf = a.cand_feat_in + static_cast<Sz>(src_off) * 16U;
        std::uint16_t* const dst_cf = a.opp_cand_feat_out + static_cast<Sz>(dst_off) * 16U;
        const std::uintptr_t cda = reinterpret_cast<std::uintptr_t>(dst_cf);
        const std::uintptr_t csa = reinterpret_cast<std::uintptr_t>(src_cf);
        if (((cda | csa) & static_cast<std::uintptr_t>(15U)) == 0U) {
            const auto* const cf_s4 = reinterpret_cast<const uint4*>(src_cf);
            auto* const cf_d4 = reinterpret_cast<uint4*>(dst_cf);
            const U32 n_u4 = copy_lc * 2U;
            for (U32 k = static_cast<U32>(lane); k < n_u4; k += 32U) {
                cf_d4[k] = cf_s4[k];
            }
        } else {
            const U32 n_u16 = copy_lc * 16U;
            for (U32 i = static_cast<U32>(lane); i < n_u16; i += 32U) {
                dst_cf[i] = src_cf[i];
            }
        }
    }
}

// ABC-1b: Extract BF16 softmax probs [tc0 + tc1, 4] from PrivQ_ema q_rank4_logits (STACK: 0).
__global__ void __launch_bounds__(256, 4) v72_extract_q_rank4_probs_bf16_kernel(
    RlExtractQRank4ProbsArgs a
) {
    const int tot = a.tc0 + a.tc1;
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= tot) {
        return;
    }
    const Sz src_off = static_cast<Sz>(c) * 4U;
    const float z0 = a.q_rk4_logits[src_off + 0U];
    const float z1 = a.q_rk4_logits[src_off + 1U];
    const float z2 = a.q_rk4_logits[src_off + 2U];
    const float z3 = a.q_rk4_logits[src_off + 3U];
    const float mx = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
    const float e0 = expf(z0 - mx);
    const float e1 = expf(z1 - mx);
    const float e2 = expf(z2 - mx);
    const float e3 = expf(z3 - mx);
    const float inv_s = 1.0F / fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
    Bf16* dst = (c < a.tc0) ? (a.dst0_bf16 + static_cast<Sz>(c) * 4U)
                            : (a.dst1_bf16 + static_cast<Sz>(c - a.tc0) * 4U);
    dst[0] = __float2bfloat16_rn(e0 * inv_s);
    dst[1] = __float2bfloat16_rn(e1 * inv_s);
    dst[2] = __float2bfloat16_rn(e2 * inv_s);
    dst[3] = __float2bfloat16_rn(e3 * inv_s);
}

// ABC-1b: Behavior-weighted soft CE backward for Actor Q_pub_rank4 (1 warp/decision, STACK: 0).
__global__ void __launch_bounds__(kThreads, 4) v72_q_pub_rank4_distill_bwd_kernel(
    RlQPubRank4DistillBwdArgs a
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (g >= a.batch) {
        return;
    }
    const U32 off = a.offsets[g];
    const int lc = static_cast<int>(a.legal_count[g]);
    if (lc <= 0) {
        return;
    }
    const bool hero_ok = (a.hero_mask == nullptr) || (a.hero_mask[g] != 0U);
    if (lc <= 1 || !hero_ok || !(a.weight > 0.0F) || !(a.loss_scale > 0.0F)) {
        for (int k = lane; k < lc; k += kWarp) {
            float* dst = a.d_q_pub_out + (static_cast<Sz>(off) + static_cast<Sz>(k)) * 4U;
            dst[0] = 0.0F;
            dst[1] = 0.0F;
            dst[2] = 0.0F;
            dst[3] = 0.0F;
        }
        return;
    }

    float p_old_sum = 0.0F;
    for (int k = lane; k < lc; k += kWarp) {
        p_old_sum += expf(a.old_logp[off + static_cast<U32>(k)]);
    }
    p_old_sum = warp_sum(p_old_sum);
    const float inv_p_sum = (p_old_sum > 1.0e-7F) ? (1.0F / p_old_sum) : 1.0F;
    const bool use_p0 = (a.p0 > 0.0F);
    const float inv_p0 = use_p0 ? (1.0F / a.p0) : 0.0F;

    float w_sum = 0.0F;
    for (int k = lane; k < lc; k += kWarp) {
        const float po = expf(a.old_logp[off + static_cast<U32>(k)]) * inv_p_sum;
        const float gate = use_p0 ? fminf(1.0F, po * inv_p0) : 1.0F;
        w_sum += po * gate;
    }
    w_sum = warp_sum(w_sum);
    if (!(w_sum > 1.0e-12F)) {
        for (int k = lane; k < lc; k += kWarp) {
            float* dst = a.d_q_pub_out + (static_cast<Sz>(off) + static_cast<Sz>(k)) * 4U;
            dst[0] = 0.0F;
            dst[1] = 0.0F;
            dst[2] = 0.0F;
            dst[3] = 0.0F;
        }
        return;
    }
    const float inv_w_sum = 1.0F / w_sum;

    float ce_loc = 0.0F;
    for (int k = lane; k < lc; k += kWarp) {
        const U32 idx = off + static_cast<U32>(k);
        const Sz r4 = static_cast<Sz>(idx) * 4U;
        const float po = expf(a.old_logp[idx]) * inv_p_sum;
        const float gate = use_p0 ? fminf(1.0F, po * inv_p0) : 1.0F;
        const float w_norm = (po * gate) * inv_w_sum;

        float t0 = fmaxf(__bfloat162float(a.priv_q_rk4_probs_bf16[r4 + 0U]), 0.0F);
        float t1 = fmaxf(__bfloat162float(a.priv_q_rk4_probs_bf16[r4 + 1U]), 0.0F);
        float t2 = fmaxf(__bfloat162float(a.priv_q_rk4_probs_bf16[r4 + 2U]), 0.0F);
        float t3 = fmaxf(__bfloat162float(a.priv_q_rk4_probs_bf16[r4 + 3U]), 0.0F);
        const float tsum = t0 + t1 + t2 + t3;
        float* dst = a.d_q_pub_out + r4;
        if (!(tsum > 0.5F)) {
            dst[0] = 0.0F;
            dst[1] = 0.0F;
            dst[2] = 0.0F;
            dst[3] = 0.0F;
            continue;
        }
        const float inv_t = 1.0F / tsum;
        t0 *= inv_t;
        t1 *= inv_t;
        t2 *= inv_t;
        t3 *= inv_t;

        const float z0 = a.actor_q_pub_logits[r4 + 0U];
        const float z1 = a.actor_q_pub_logits[r4 + 1U];
        const float z2 = a.actor_q_pub_logits[r4 + 2U];
        const float z3 = a.actor_q_pub_logits[r4 + 3U];
        const float mx = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
        const float e0 = expf(z0 - mx);
        const float e1 = expf(z1 - mx);
        const float e2 = expf(z2 - mx);
        const float e3 = expf(z3 - mx);
        const float se = fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
        const float inv_se = 1.0F / se;
        const float lse = mx + logf(se);

        const float sc = a.weight * a.loss_scale * w_norm;
        dst[0] = sc * (e0 * inv_se - t0);
        dst[1] = sc * (e1 * inv_se - t1);
        dst[2] = sc * (e2 * inv_se - t2);
        dst[3] = sc * (e3 * inv_se - t3);

        if (a.loss_out2 != nullptr) {
            const float ce =
                -(t0 * (z0 - lse) + t1 * (z1 - lse) + t2 * (z2 - lse) + t3 * (z3 - lse));
            ce_loc += w_norm * ce;
        }
    }
    if (a.loss_out2 != nullptr) {
        const float ce_tot = warp_sum(ce_loc);
        if (lane == 0) {
            atomicAdd(&a.loss_out2[0], ce_tot * a.weight * a.loss_scale);
            atomicAdd(&a.loss_out2[1], 1.0F);
        }
    }
}

// ABC-2: Extract all-4-seat [B, 4, 4] + [B, hl_bins] BF16 probs from PrivV_ema (STACK: 0).
__global__ void __launch_bounds__(kThreads, 4) v72_extract_priv_vh_probs_bf16_kernel(
    RlExtractPrivVhProbsArgs a
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (b >= a.batch) {
        return;
    }

    if (a.rank4_logits_rel != nullptr && a.out_rk4_bf16 != nullptr) {
        const Sz off16 = static_cast<Sz>(b) * 16U;
        const float z = (lane < 16) ? a.rank4_logits_rel[off16 + static_cast<Sz>(lane)] : -FLT_MAX;
        float mx = z;
        mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, 2));
        const float ex = (lane < 16) ? expf(z - mx) : 0.0F;
        float se = ex;
        se += __shfl_xor_sync(kFullMask, se, 1);
        se += __shfl_xor_sync(kFullMask, se, 2);
        if (lane < 16) {
            a.out_rk4_bf16[off16 + static_cast<Sz>(lane)] =
                __float2bfloat16_rn(ex / fmaxf(se, 1.0e-30F));
        }
    }

    if (a.hlgauss_logits != nullptr && a.out_hlg_bf16 != nullptr && a.hl_bins > 0 &&
        a.hl_bins <= 32) {
        const Sz bins = static_cast<Sz>(a.hl_bins);
        const Sz off_h = static_cast<Sz>(b) * bins;
        const bool act = (lane < a.hl_bins);
        const float hz = act ? a.hlgauss_logits[off_h + static_cast<Sz>(lane)] : -FLT_MAX;
        const float hmx = warp_max(hz);
        const float hex = act ? expf(hz - hmx) : 0.0F;
        const float hse = warp_sum(hex);
        if (act) {
            a.out_hlg_bf16[off_h + static_cast<Sz>(lane)] =
                __float2bfloat16_rn(hex / fmaxf(hse, 1.0e-30F));
        }
    }
}

// ABC-2: Mask-preserving 4-seat Rank-4 target blend (STACK: 0).
// Strictly enforces valid_rk4 = hero_ok && (sum(src_rk4_soft) > 0.5F) BEFORE blending so
// zeroed held-out 1/8 TV lanes and non-hero rows NEVER get unmasked!
__global__ void __launch_bounds__(256, 4) v72_blend_actor_vh_rank4_kernel(
    RlBlendActorVhRank4Args a
) {
    const int row = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total_rows = a.batch * 4;
    if (row >= total_rows) {
        return;
    }
    const int b = row >> 2;
    const Sz off4 = static_cast<Sz>(row) * 4U;
    const bool hero_ok = (a.hero_mask_opt == nullptr) || (a.hero_mask_opt[b] != 0U);
    const float y0 = a.src_rk4_soft[off4 + 0U];
    const float y1 = a.src_rk4_soft[off4 + 1U];
    const float y2 = a.src_rk4_soft[off4 + 2U];
    const float y3 = a.src_rk4_soft[off4 + 3U];
    const float ysum = y0 + y1 + y2 + y3;
    float* dst = a.dst_rk4_soft + off4;
    if (!hero_ok || !(ysum > 0.5F)) {
        dst[0] = 0.0F;
        dst[1] = 0.0F;
        dst[2] = 0.0F;
        dst[3] = 0.0F;
        return;
    }
    const float beta = fminf(fmaxf(a.beta, 0.0F), 1.0F);
    float p0 = fmaxf(__bfloat162float(a.priv_v_rk4_bf16[off4 + 0U]), 0.0F);
    float p1 = fmaxf(__bfloat162float(a.priv_v_rk4_bf16[off4 + 1U]), 0.0F);
    float p2 = fmaxf(__bfloat162float(a.priv_v_rk4_bf16[off4 + 2U]), 0.0F);
    float p3 = fmaxf(__bfloat162float(a.priv_v_rk4_bf16[off4 + 3U]), 0.0F);
    const float psum = p0 + p1 + p2 + p3;
    if (psum > 1.0e-6F) {
        const float inv_p = 1.0F / psum;
        p0 *= inv_p;
        p1 *= inv_p;
        p2 *= inv_p;
        p3 *= inv_p;
    } else {
        p0 = y0;
        p1 = y1;
        p2 = y2;
        p3 = y3;
    }
    const float omb = 1.0F - beta;
    dst[0] = omb * y0 + beta * p0;
    dst[1] = omb * y1 + beta * p1;
    dst[2] = omb * y2 + beta * p2;
    dst[3] = omb * y3 + beta * p3;
}

}  // namespace hydra3::v72
