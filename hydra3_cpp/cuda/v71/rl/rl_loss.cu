#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "hydra3/v71/rl.hpp"

namespace hydra3::v71::kernels {

namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;
using sz = std::size_t;

constexpr unsigned int kFullMask = 0xFFFFFFFFU;
constexpr int kLossThreads = 256;
constexpr int kLossWarps = kLossThreads / 32;
constexpr unsigned int kLossMaxCtas = 64U;
constexpr int kEmaThreads = 256;
constexpr float kRatioMinSentinel = 1.0e9F;
static_assert(kRlLossMetricCount <= 32);

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, s);
    }
    return v;
}

__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFullMask, v, s));
    }
    return v;
}

struct Softmax4 {
    float lse;
    float p0;
    float p1;
    float p2;
    float p3;
};

__device__ __forceinline__ Softmax4 softmax4(float z0, float z1, float z2, float z3) {
    const float m = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
    const float e0 = expf(z0 - m);
    const float e1 = expf(z1 - m);
    const float e2 = expf(z2 - m);
    const float e3 = expf(z3 - m);
    const float se = fmaxf(e0 + e1 + e2 + e3, 1.0e-30F);
    const float inv = 1.0F / se;
    return {m + logf(se), e0 * inv, e1 * inv, e2 * inv, e3 * inv};
}

__device__ __forceinline__ float centered_util4(float p0, float p1, float p2, float p3, float lam) {
    const float wbar = (9.0F - lam) * (1.0F / 24.0F);
    const float inv_sig =
        1.0F / sqrtf(fmaxf((lam * lam + 6.0F * lam + 33.0F) * (1.0F / 192.0F), 1.0e-12F));
    const float w0 = (1.0F - wbar) * inv_sig;
    const float w1 = (0.5F - wbar) * inv_sig;
    const float w2 = -wbar * inv_sig;
    const float w3 = (-lam * (1.0F / 6.0F) - wbar) * inv_sig;
    return w0 * p0 + w1 * p1 + w2 * p2 + w3 * p3;
}

__device__ __forceinline__ float safe_ref_logp(const float* buf, u32 idx) {
    const float v = buf[idx];
    return isfinite(v) ? fmaxf(v, -80.0F) : -80.0F;
}

__global__ void __launch_bounds__(32, 4) v71_rl_init_metrics_kernel(float* __restrict__ metrics) {
    const int i = static_cast<int>(threadIdx.x);
    if (i < kRlLossMetricCount) {
        metrics[i] = (i == kRlMetRatioMin) ? kRatioMinSentinel : 0.0F;
    }
}

__device__ __forceinline__ void rl_actor_row_bwd(
    const V71RlLossConfig& cfg,
    const V71RlLossViews& v,
    int b,
    int lane,
    float inv_aw,
    float* s_row
) {
    const int lc = static_cast<int>(v.legal_count[b]);
    const int ch = static_cast<int>(v.chosen_idx[b]);
    const u32 off = v.offsets[b];
    const float aw = (v.actor_weight != nullptr) ? fmaxf(v.actor_weight[b], 0.0F) : 1.0F;
    if (!(lc > 1 && ch < lc && aw > 0.0F &&
          static_cast<u64>(off) + static_cast<u64>(lc) <= static_cast<u64>(cfg.cand_cap))) {
        return;
    }

    float mx = -INFINITY;
    float z_mine = 0.0F;
    for (int k = lane; k < lc; k += 32) {
        const float z = v.logits[off + static_cast<u32>(k)];
        mx = fmaxf(mx, z);
        if (k == ch) {
            z_mine = z;
        }
    }
    mx = wmax(mx);
    const float z_ch = __shfl_sync(kFullMask, z_mine, ch & 31);

    float se = 0.0F;
    float sedz = 0.0F;
    for (int k = lane; k < lc; k += 32) {
        const float dz = v.logits[off + static_cast<u32>(k)] - mx;
        const float ex = expf(dz);
        se += ex;
        sedz += (ex > 0.0F) ? (ex * dz) : 0.0F;
    }
    se = fmaxf(wsum(se), 1.0e-30F);
    sedz = wsum(sedz);
    const float inv_se = 1.0F / se;
    const float lse_o = logf(se);
    const float lse = mx + lse_o;
    const float logp_ch = z_ch - lse;

    // A2-C8: True off-policy CHORD BC pass (sg(p*(1-p)) weighted NLL; no PPO/KL/entropy).
    if (cfg.chord_off_policy) {
        if (cfg.chord_coef <= 0.0F) {
            return;
        }
        const float p_ch = expf(logp_ch);
        const float phi = fmaxf(p_ch * (1.0F - p_ch), 0.0F);
        const float scale = cfg.chord_coef * phi;
        if (v.d_logits != nullptr) {
            const float gsc = aw * inv_aw * scale;
            for (int k = lane; k < lc; k += 32) {
                const u32 idx = off + static_cast<u32>(k);
                const float pk = expf(v.logits[idx] - mx) * inv_se;
                const float ind = (k == ch) ? 1.0F : 0.0F;
                v.d_logits[idx] = gsc * (pk - ind);
            }
        }
        if (lane == 0 && s_row != nullptr) {
            s_row[kRlMetChordLoss] += aw * scale * (-logp_ch);
            s_row[kRlMetActiveWeight] += aw;
            s_row[kRlMetActorRows] += 1.0F;
        }
        return;
    }

    const float ent = lse_o - sedz * inv_se;

    const bool has_bc = (v.anchor_cand_logp != nullptr);
    const bool has_ema = (v.ema_cand_logp != nullptr);
    float kl_bc = 0.0F;
    float kl_ema = 0.0F;
    if (has_bc || has_ema) {
        float kl_fwd = 0.0F;
        float kl_jsd = 0.0F;
        for (int k = lane; k < lc; k += 32) {
            const u32 idx = off + static_cast<u32>(k);
            const float z_k = v.logits[idx];
            const float lp = z_k - lse;
            const float pk = expf(z_k - mx) * inv_se;
            if (has_bc) {
                const float ref_lp = safe_ref_logp(v.anchor_cand_logp, idx);
                const float qk = expf(ref_lp);
                const float log_m = logf(fmaxf(0.5F * (pk + qk), 1.0e-30F));
                kl_bc += pk * (lp - ref_lp);
                kl_fwd += qk * (ref_lp - lp);
                kl_jsd += 0.5F * (pk * (lp - log_m) + qk * (ref_lp - log_m));
            }
            if (has_ema) {
                kl_ema += pk * (lp - safe_ref_logp(v.ema_cand_logp, idx));
            }
        }
        kl_bc = has_bc ? wsum(kl_bc) : 0.0F;
        kl_fwd = has_bc ? wsum(kl_fwd) : 0.0F;
        kl_jsd = has_bc ? wsum(kl_jsd) : 0.0F;
        kl_ema = has_ema ? wsum(kl_ema) : 0.0F;
        if (lane == 0 && s_row != nullptr && has_bc) {
            s_row[kRlMetAnchorKlFwd] += aw * fmaxf(kl_fwd, 0.0F);
            s_row[kRlMetAnchorKlJsd] += aw * fmaxf(kl_jsd, 0.0F);
        }
    }

    const float old_lp = (v.old_logp != nullptr) ? v.old_logp[b] : logp_ch;
    const float adv = (v.adv != nullptr) ? v.adv[b] : 0.0F;
    const float raw_lr = logp_ch - old_lp;
    const float log_ratio = fminf(fmaxf(raw_lr, -20.0F), 20.0F);
    const float ratio = expf(log_ratio);

    const float lo = 1.0F - cfg.clip_lo;
    const float hi = 1.0F + cfg.clip_hi;
    const float r_clip = fminf(fmaxf(ratio, lo), hi);

    float pol_loss = 0.0F;
    float c_pol = 0.0F;
    bool clip_hi = false;
    bool clip_lo = false;
    if (cfg.use_cispo) {
        pol_loss = -r_clip * adv * logp_ch;
        c_pol = r_clip * adv;
        clip_hi = (ratio > hi);
        clip_lo = (ratio < lo);
    } else {
        const float surr_base = fminf(ratio * adv, r_clip * adv);
        const bool dual_clipped = (adv < 0.0F) && (cfg.dual_clip > 1.0F) && (ratio > cfg.dual_clip);
        const float dual_floor = cfg.dual_clip * adv;
        pol_loss = dual_clipped ? (-dual_floor) : (-surr_base);
        clip_hi = ((adv > 0.0F) && (ratio > hi)) || dual_clipped;
        clip_lo = (adv < 0.0F) && (ratio < lo);
        const bool unclipped = (!clip_hi) && (!clip_lo) && (raw_lr > -20.0F) && (raw_lr < 20.0F);
        c_pol = unclipped ? (ratio * adv) : 0.0F;
    }

    const std::uint8_t cat = (v.ent_category != nullptr) ? v.ent_category[b] : kEntCatDiscard;
    const bool is_win = (v.is_win_choice != nullptr) && (v.is_win_choice[b] != 0U);
    const float base_ent = (cat == kEntCatCall)
        ? cfg.ent_call_coef
        : ((cat == kEntCatRiichi) ? cfg.ent_riichi_coef
                                  : ((cat == kEntCatKan) ? cfg.ent_kan_coef : cfg.ent_disc_coef));
    const float ent_coef = is_win ? 0.0F : base_ent;

    if (v.d_logits != nullptr) {
        const float kl_bc_c = (has_bc && cfg.kl_bc_coef > 0.0F) ? cfg.kl_bc_coef : 0.0F;
        const float kl_ema_c = (has_ema && cfg.kl_ema_coef > 0.0F) ? cfg.kl_ema_coef : 0.0F;
        const float gsc = aw * inv_aw;
        for (int k = lane; k < lc; k += 32) {
            const u32 idx = off + static_cast<u32>(k);
            const float z_k = v.logits[idx];
            const float lp = z_k - lse;
            const float pk = expf(z_k - mx) * inv_se;
            const float ind = (k == ch) ? 1.0F : 0.0F;
            float g = c_pol * (pk - ind) + ent_coef * pk * (lp + ent);
            if (kl_bc_c > 0.0F) {
                g += kl_bc_c * pk * ((lp - safe_ref_logp(v.anchor_cand_logp, idx)) - kl_bc);
            }
            if (kl_ema_c > 0.0F) {
                g += kl_ema_c * pk * ((lp - safe_ref_logp(v.ema_cand_logp, idx)) - kl_ema);
            }
            v.d_logits[idx] = gsc * g;
        }
    }

    if (lane == 0 && s_row != nullptr) {
        const float k3_kl = (fabsf(log_ratio) < 1.0e-3F) ? (0.5F * log_ratio * log_ratio)
                                                         : fmaxf((ratio - 1.0F) - log_ratio, 0.0F);
        s_row[kRlMetPolLoss] += aw * pol_loss;
        s_row[kRlMetActiveWeight] += aw;
        s_row[kRlMetActorRows] += 1.0F;
        s_row[kRlMetEp0InitKl] += k3_kl;
        if (has_bc) {
            const float kl_bc_pos = fmaxf(kl_bc, 0.0F);
            s_row[kRlMetExactAnchorKl] += aw * kl_bc_pos;
            s_row[kRlMetExactAnchorKlGt05] += (kl_bc > 0.05F) ? 1.0F : 0.0F;
        }
        if (has_ema) {
            s_row[kRlMetExactEmaKl] += aw * fmaxf(kl_ema, 0.0F);
        }
        s_row[kRlMetClipHiFrac] += clip_hi ? 1.0F : 0.0F;
        s_row[kRlMetClipLoFrac] += clip_lo ? 1.0F : 0.0F;
        s_row[kRlMetClipFrac] += (clip_hi || clip_lo) ? 1.0F : 0.0F;
        s_row[kRlMetRatioMin] = fminf(s_row[kRlMetRatioMin], ratio);
        s_row[kRlMetRatioMax] = fmaxf(s_row[kRlMetRatioMax], ratio);
        if (!is_win) {
            if (cat == kEntCatCall) {
                s_row[kRlMetEntCallSum] += ent;
                s_row[kRlMetEntCallCnt] += 1.0F;
            } else if (cat == kEntCatRiichi) {
                s_row[kRlMetEntRiiSum] += ent;
                s_row[kRlMetEntRiiCnt] += 1.0F;
            } else if (cat == kEntCatKan) {
                s_row[kRlMetEntKanSum] += ent;
                s_row[kRlMetEntKanCnt] += 1.0F;
            } else {
                s_row[kRlMetEntDiscSum] += ent;
                s_row[kRlMetEntDiscCnt] += 1.0F;
            }
        } else {
            s_row[kRlMetWinProbSum] += expf(logp_ch);
            s_row[kRlMetWinChoiceCnt] += 1.0F;
        }
    }
}

__device__ __forceinline__ void rl_critic_row_bwd(
    const V71RlLossConfig& cfg,
    const V71RlLossViews& v,
    int b,
    float inv_cw,
    float* s_row
) {
    const float cw = (v.critic_weight != nullptr) ? fmaxf(v.critic_weight[b], 0.0F) : 1.0F;
    if (cw <= 0.0F) {
        return;
    }
    const sz vb = static_cast<sz>(b) * 4U;
    const float* z = v.value_4c + vb;
    const float* q = v.ret_v4 + vb;
    float z0 = z[0], z1 = z[1], z2 = z[2], z3 = z[3];
    if (cfg.residual_critic && v.kyoku_start_p4 != nullptr) {
        const float* qk = v.kyoku_start_p4 + vb;
        const float q0 = qk[0], q1 = qk[1], q2 = qk[2], q3 = qk[3];
        if (isfinite(q0) && isfinite(q1) && isfinite(q2) && isfinite(q3) &&
            (q0 + q1 + q2 + q3) > 0.5F) {
            z0 += logf(fmaxf(q0, 0.0F) + 1.0e-5F);
            z1 += logf(fmaxf(q1, 0.0F) + 1.0e-5F);
            z2 += logf(fmaxf(q2, 0.0F) + 1.0e-5F);
            z3 += logf(fmaxf(q3, 0.0F) + 1.0e-5F);
        }
    }
    const Softmax4 sm = softmax4(z0, z1, z2, z3);
    const float ce = sm.lse - (q[0] * z0 + q[1] * z1 + q[2] * z2 + q[3] * z3);

    if (v.d_value_4c != nullptr) {
        const float sc = cfg.value_coef * cw * inv_cw;
        v.d_value_4c[vb] = sc * (sm.p0 - q[0]);
        v.d_value_4c[vb + 1U] = sc * (sm.p1 - q[1]);
        v.d_value_4c[vb + 2U] = sc * (sm.p2 - q[2]);
        v.d_value_4c[vb + 3U] = sc * (sm.p3 - q[3]);
    }

    if (s_row != nullptr) {
        const float pred_u = centered_util4(sm.p0, sm.p1, sm.p2, sm.p3, cfg.ppo_lambda);
        const float tgt_u = centered_util4(q[0], q[1], q[2], q[3], cfg.ppo_lambda);
        const float err = pred_u - tgt_u;
        s_row[kRlMetValLoss] += cw * ce;
        s_row[kRlMetCriticRows] += 1.0F;
        s_row[kRlMetCriticWeight] += cw;
        s_row[kRlMetPredValSum] += pred_u;
        s_row[kRlMetTgtValSum] += tgt_u;
        s_row[kRlMetValSqErr] += err * err;
        s_row[kRlMetTgtSqSum] += tgt_u * tgt_u;
    }
}

__global__ void __launch_bounds__(kLossThreads, 4) v71_rl_dapo_cispo_kl_loss_kernel(
    V71RlLossConfig cfg,
    V71RlLossViews v
) {
    __shared__ float s_wred[kLossWarps][2];
    __shared__ float s_inv[2];
    __shared__ float s_met[kLossWarps][kRlLossMetricCount];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const bool has_act = !cfg.critic_only && (!cfg.chord_off_policy || cfg.chord_coef > 0.0F) &&
        (v.logits != nullptr) && (v.offsets != nullptr) && (v.legal_count != nullptr) &&
        (v.chosen_idx != nullptr) && (cfg.cand_cap > 0);
    const bool has_val = !cfg.chord_off_policy && (v.value_4c != nullptr) &&
        (v.ret_v4 != nullptr) && (cfg.value_coef > 0.0F);

    // Pass 1: exact minibatch active actor/critic weight sums (zero host sync).
    float loc_aw = 0.0F;
    float loc_cw = 0.0F;
    for (int i = tid; i < cfg.batch; i += kLossThreads) {
        if (has_act) {
            const int lc = static_cast<int>(v.legal_count[i]);
            const int ch = static_cast<int>(v.chosen_idx[i]);
            const u64 end = static_cast<u64>(v.offsets[i]) + static_cast<u64>(lc);
            const float aw = (v.actor_weight != nullptr) ? fmaxf(v.actor_weight[i], 0.0F) : 1.0F;
            if (lc > 1 && ch < lc && aw > 0.0F && end <= static_cast<u64>(cfg.cand_cap)) {
                loc_aw += aw;
            }
        }
        if (has_val) {
            const float cw = (v.critic_weight != nullptr) ? fmaxf(v.critic_weight[i], 0.0F) : 1.0F;
            if (cw > 0.0F) {
                loc_cw += cw;
            }
        }
    }
    loc_aw = wsum(loc_aw);
    loc_cw = wsum(loc_cw);
    if (lane == 0) {
        s_wred[warp][0] = loc_aw;
        s_wred[warp][1] = loc_cw;
    }
    if (lane < kRlLossMetricCount) {
        s_met[warp][lane] = (lane == kRlMetRatioMin) ? kRatioMinSentinel : 0.0F;
    }
    __syncthreads();

    if (warp == 0 && lane < 2) {
        float tot = 0.0F;
#pragma unroll
        for (int w = 0; w < kLossWarps; ++w) {
            tot += s_wred[w][lane];
        }
        s_inv[lane] = (tot > 0.0F) ? (1.0F / fmaxf(tot, 1.0F)) : 0.0F;
    }
    __syncthreads();

    const float inv_aw = s_inv[0];
    const float inv_cw = s_inv[1];
    float* s_row = (v.d_metrics != nullptr) ? s_met[warp] : nullptr;

    // Pass 2: warp-per-decision actor DAPO/CISPO + dual-anchor KL + win-masked entropy & critic CE.
    const int stride = static_cast<int>(gridDim.x) * kLossWarps;
    for (int b = static_cast<int>(blockIdx.x) * kLossWarps + warp; b < cfg.batch; b += stride) {
        if (has_act) {
            rl_actor_row_bwd(cfg, v, b, lane, inv_aw, s_row);
        }
        if (has_val && lane == 0) {
            rl_critic_row_bwd(cfg, v, b, inv_cw, s_row);
        }
    }

    if (v.d_metrics == nullptr) {
        return;
    }
    __syncthreads();

    if (warp == 0 && lane < kRlLossMetricCount) {
        if (lane == kRlMetRatioMin) {
            float mn = kRatioMinSentinel;
#pragma unroll
            for (int w = 0; w < kLossWarps; ++w) {
                mn = fminf(mn, s_met[w][kRlMetRatioMin]);
            }
            if (mn < kRatioMinSentinel) {
                atomicMin(
                    reinterpret_cast<unsigned int*>(&v.d_metrics[kRlMetRatioMin]),
                    __float_as_uint(fmaxf(mn, 0.0F))
                );
            }
        } else if (lane == kRlMetRatioMax) {
            float mx = 0.0F;
#pragma unroll
            for (int w = 0; w < kLossWarps; ++w) {
                mx = fmaxf(mx, s_met[w][kRlMetRatioMax]);
            }
            if (mx > 0.0F) {
                atomicMax(
                    reinterpret_cast<unsigned int*>(&v.d_metrics[kRlMetRatioMax]),
                    __float_as_uint(mx)
                );
            }
        } else {
            float tot = 0.0F;
#pragma unroll
            for (int w = 0; w < kLossWarps; ++w) {
                tot += s_met[w][lane];
            }
            if (tot != 0.0F) {
                atomicAdd(&v.d_metrics[lane], tot);
            }
        }
    }
}

__global__ void __launch_bounds__(kEmaThreads, 4) v71_ema_update_vec4_kernel(
    float* __restrict__ ema,
    const float* __restrict__ src,
    sz numel,
    float decay,
    bool aligned16
) {
    const float one_minus_d = 1.0F - decay;
    const sz tid = static_cast<sz>(blockIdx.x) * static_cast<sz>(kEmaThreads) + threadIdx.x;
    const sz stride = static_cast<sz>(gridDim.x) * static_cast<sz>(kEmaThreads);
    if (aligned16) {
        const sz n4 = numel >> 2U;
        auto* ema4 = reinterpret_cast<float4*>(ema);
        const auto* src4 = reinterpret_cast<const float4*>(src);
        for (sz i = tid; i < n4; i += stride) {
            const float4 e = ema4[i];
            const float4 s = src4[i];
            ema4[i] = make_float4(
                decay * e.x + one_minus_d * s.x,
                decay * e.y + one_minus_d * s.y,
                decay * e.z + one_minus_d * s.z,
                decay * e.w + one_minus_d * s.w
            );
        }
        const sz tail = n4 << 2U;
        for (sz i = tail + tid; i < numel; i += stride) {
            ema[i] = decay * ema[i] + one_minus_d * src[i];
        }
    } else {
        for (sz i = tid; i < numel; i += stride) {
            ema[i] = decay * ema[i] + one_minus_d * src[i];
        }
    }
}

}  // namespace

void launch_v71_rl_dapo_cispo_kl_loss(
    const V71RlLossConfig& cfg,
    const V71RlLossViews& views,
    cudaStream_t stream
) {
    if (views.d_metrics != nullptr) {
        v71_rl_init_metrics_kernel<<<1U, 32U, 0U, stream>>>(views.d_metrics);
    }
    if (views.d_logits != nullptr && cfg.cand_cap > 0) {
        (void)cudaMemsetAsync(
            views.d_logits,
            0,
            static_cast<sz>(cfg.cand_cap) * sizeof(float),
            stream
        );
    }
    if (views.d_value_4c != nullptr && cfg.batch > 0) {
        (void)cudaMemsetAsync(
            views.d_value_4c,
            0,
            static_cast<sz>(cfg.batch) * 4U * sizeof(float),
            stream
        );
    }
    if (cfg.batch <= 0) {
        return;
    }
    const auto need = static_cast<unsigned int>((cfg.batch + kLossWarps - 1) / kLossWarps);
    const unsigned int grid = (need < kLossMaxCtas) ? need : kLossMaxCtas;
    v71_rl_dapo_cispo_kl_loss_kernel<<<grid, kLossThreads, 0U, stream>>>(cfg, views);
}

void launch_v71_ema_update(
    float* d_ema_f32,
    const float* d_src_f32,
    std::size_t numel,
    float decay,
    cudaStream_t stream
) {
    if (d_ema_f32 == nullptr || d_src_f32 == nullptr || numel == 0U) {
        return;
    }
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(d_ema_f32) & 15U) == 0U) &&
        ((reinterpret_cast<std::uintptr_t>(d_src_f32) & 15U) == 0U);
    const sz work = aligned16 ? ((numel + 3U) >> 2U) : numel;
    const auto grid = static_cast<unsigned int>(
        std::max<sz>(1U, std::min<sz>((work + kEmaThreads - 1U) / kEmaThreads, 2048U))
    );
    v71_ema_update_vec4_kernel<<<grid, kEmaThreads, 0U, stream>>>(
        d_ema_f32,
        d_src_f32,
        numel,
        decay,
        aligned16
    );
}

}  // namespace hydra3::v71::kernels
