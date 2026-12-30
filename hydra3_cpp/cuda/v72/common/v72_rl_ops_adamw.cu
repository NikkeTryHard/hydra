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

__global__ void __launch_bounds__(256, 4) v72_rl_cautious_adamw_anchor_kernel(
    RlAdamWAnchorConfig cfg,
    RlAdamWAnchorViews vw
) {
    if (vw.d_nonfinite != nullptr && *vw.d_nonfinite != 0U) {
        return;
    }
    float gscale = 1.0F;
    if (cfg.max_grad_norm > 0.0F && vw.d_grad_norm_sq != nullptr) {
        const float gsq = vw.d_grad_norm_sq[0];
        if (!isfinite(gsq)) {
            return;
        }
        const float gn = sqrtf(fmaxf(gsq, 0.0F));
        if (gn > cfg.max_grad_norm) {
            gscale = cfg.max_grad_norm / gn;
        }
    }

    const Sz idx = (static_cast<Sz>(blockIdx.x) * 256U + static_cast<Sz>(threadIdx.x)) * 4U;
    const bool full4 = (idx + 4U <= cfg.numel);
    const bool has_anc = (vw.anchor_f32 != nullptr);

    float4 w = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    float4 wa = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    float4 g = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    float4 m = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    float4 vv = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    std::uint8_t fl0 = kRlAdamPadMask;
    std::uint8_t fl1 = kRlAdamPadMask;
    std::uint8_t fl2 = kRlAdamPadMask;
    std::uint8_t fl3 = kRlAdamPadMask;

    if (full4) {
        w = *reinterpret_cast<const float4*>(vw.param_f32 + idx);
        if (has_anc) {
            wa = *reinterpret_cast<const float4*>(vw.anchor_f32 + idx);
        }
        g = *reinterpret_cast<const float4*>(vw.grad_f32 + idx);
        m = *reinterpret_cast<const float4*>(vw.m_f32 + idx);
        vv = *reinterpret_cast<const float4*>(vw.v_f32 + idx);
        if (vw.wd_mask != nullptr) {
            fl0 = vw.wd_mask[idx + 0U];
            fl1 = vw.wd_mask[idx + 1U];
            fl2 = vw.wd_mask[idx + 2U];
            fl3 = vw.wd_mask[idx + 3U];
        } else if (vw.live_mask4_opt != nullptr || vw.wd_mask4_opt != nullptr) {
            const Sz q = idx >> 2U;
            const std::uint8_t lm = (vw.live_mask4_opt != nullptr) ? vw.live_mask4_opt[q] : 0x0FU;
            const std::uint8_t wm = (vw.wd_mask4_opt != nullptr) ? vw.wd_mask4_opt[q] : 0x0FU;
            auto decode_fl = [&](unsigned int lane_b) noexcept -> std::uint8_t {
                if (((lm >> lane_b) & 1U) == 0U) {
                    return kRlAdamPadMask;
                }
                return (((wm >> lane_b) & 1U) != 0U) ? kRlAdamWdApply : kRlAdamWdExempt;
            };
            fl0 = decode_fl(0U);
            fl1 = decode_fl(1U);
            fl2 = decode_fl(2U);
            fl3 = decode_fl(3U);
        } else {
            fl0 = kRlAdamWdApply;
            fl1 = kRlAdamWdApply;
            fl2 = kRlAdamWdApply;
            fl3 = kRlAdamWdApply;
        }
    } else if (idx < cfg.numel) {
        const Sz q = idx >> 2U;
        const std::uint8_t lm = (vw.live_mask4_opt != nullptr) ? vw.live_mask4_opt[q] : 0x0FU;
        const std::uint8_t wm = (vw.wd_mask4_opt != nullptr) ? vw.wd_mask4_opt[q] : 0x0FU;
        auto load_one =
            [&](Sz k, float& wk, float& wak, float& gk, float& mk, float& vk, std::uint8_t& fk) {
                const Sz p = idx + k;
                if (p < cfg.numel) {
                    wk = vw.param_f32[p];
                    wak = has_anc ? vw.anchor_f32[p] : 0.0F;
                    gk = vw.grad_f32[p];
                    mk = vw.m_f32[p];
                    vk = vw.v_f32[p];
                    if (vw.wd_mask != nullptr) {
                        fk = vw.wd_mask[p];
                    } else if (vw.live_mask4_opt != nullptr || vw.wd_mask4_opt != nullptr) {
                        const auto lane_b = static_cast<unsigned int>(k);
                        fk = (((lm >> lane_b) & 1U) == 0U)
                            ? kRlAdamPadMask
                            : ((((wm >> lane_b) & 1U) != 0U) ? kRlAdamWdApply : kRlAdamWdExempt);
                    } else {
                        fk = kRlAdamWdApply;
                    }
                }
            };
        load_one(0U, w.x, wa.x, g.x, m.x, vv.x, fl0);
        load_one(1U, w.y, wa.y, g.y, m.y, vv.y, fl1);
        load_one(2U, w.z, wa.z, g.z, m.z, vv.z, fl2);
        load_one(3U, w.w, wa.w, g.w, m.w, vv.w, fl3);
    }

    const bool ok0 = ((fl0 & kRlAdamPadMask) == 0U);
    const bool ok1 = ((fl1 & kRlAdamPadMask) == 0U);
    const bool ok2 = ((fl2 & kRlAdamPadMask) == 0U);
    const bool ok3 = ((fl3 & kRlAdamPadMask) == 0U);

    int lane_valid = 0;
    U32 a_mask = 0U;
    float u0 = 0.0F;
    float u1 = 0.0F;
    float u2 = 0.0F;
    float u3 = 0.0F;
    const float gx = g.x * gscale;
    const float gy = g.y * gscale;
    const float gz = g.z * gscale;
    const float gw = g.w * gscale;
    if (ok0) {
        ++lane_valid;
        u0 = rl_adamw_moment_step(gx, m.x, vv.x, cfg, a_mask, 1U);
    }
    if (ok1) {
        ++lane_valid;
        u1 = rl_adamw_moment_step(gy, m.y, vv.y, cfg, a_mask, 2U);
    }
    if (ok2) {
        ++lane_valid;
        u2 = rl_adamw_moment_step(gz, m.z, vv.z, cfg, a_mask, 4U);
    }
    if (ok3) {
        ++lane_valid;
        u3 = rl_adamw_moment_step(gw, m.w, vv.w, cfg, a_mask, 8U);
    }

    // All 32 warp lanes (128-element group) participate unconditionally in phi reduction.
    float phi = 1.0F;
    if (cfg.cautious_mask) {
        const float warp_act = warp_sum(static_cast<float>(__popc(a_mask)));
        const float warp_valid = warp_sum(static_cast<float>(lane_valid));
        const float mean_mask = (warp_valid > 0.0F) ? (warp_act / warp_valid) : 1.0F;
        phi = 1.0F / fmaxf(mean_mask, 0.25F);
    }

    if (ok0) {
        w.x = rl_adamw_apply_update(
            w.x,
            wa.x,
            u0,
            phi,
            (a_mask & 1U) != 0U,
            (fl0 & kRlAdamWdApply) != 0U,
            has_anc,
            cfg
        );
    }
    if (ok1) {
        w.y = rl_adamw_apply_update(
            w.y,
            wa.y,
            u1,
            phi,
            (a_mask & 2U) != 0U,
            (fl1 & kRlAdamWdApply) != 0U,
            has_anc,
            cfg
        );
    }
    if (ok2) {
        w.z = rl_adamw_apply_update(
            w.z,
            wa.z,
            u2,
            phi,
            (a_mask & 4U) != 0U,
            (fl2 & kRlAdamWdApply) != 0U,
            has_anc,
            cfg
        );
    }
    if (ok3) {
        w.w = rl_adamw_apply_update(
            w.w,
            wa.w,
            u3,
            phi,
            (a_mask & 8U) != 0U,
            (fl3 & kRlAdamWdApply) != 0U,
            has_anc,
            cfg
        );
    }

    if (full4 && ok0 && ok1 && ok2 && ok3) {
        *reinterpret_cast<float4*>(vw.param_f32 + idx) = w;
        *reinterpret_cast<float4*>(vw.m_f32 + idx) = m;
        *reinterpret_cast<float4*>(vw.v_f32 + idx) = vv;
        if (vw.param_bf16 != nullptr) {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(w.x, w.y);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(w.z, w.w);
            uint2 packed{};
            packed.x = *reinterpret_cast<const U32*>(&b0);
            packed.y = *reinterpret_cast<const U32*>(&b1);
            *reinterpret_cast<uint2*>(vw.param_bf16 + idx) = packed;
        }
    } else if (lane_valid > 0) {
        auto store_one = [&](Sz k, bool ok, float wk, float mk, float vk) {
            if (!ok) {
                return;
            }
            const Sz p = idx + k;
            vw.param_f32[p] = wk;
            vw.m_f32[p] = mk;
            vw.v_f32[p] = vk;
            if (vw.param_bf16 != nullptr) {
                vw.param_bf16[p] = __float2bfloat16(wk);
            }
        };
        store_one(0U, ok0, w.x, m.x, vv.x);
        store_one(1U, ok1, w.y, m.y, vv.y);
        store_one(2U, ok2, w.z, m.z, vv.z);
        store_one(3U, ok3, w.w, m.w, vv.w);
    }
}

// Information-Respecting Privileged Reverse-KL Stage-2B Gradient:
//   L_rev(s; w) = KL(s || p_w), where log p_w(a) = log pi_old(a) + Q_priv(w, a) / T - log Z_w.
// Because T * E_w[KL(s || p_w)] = T * KL(s || p_*) + (E_w[F(Q_w)] - F(E_w Q_w)),
// and log Z_w cancels identically in the softmax VJP:
//   d L_rev / d z_i = p_cur_i * ((log p_cur_i - l_w_i) - sum_j p_cur_j * (log p_cur_j - l_w_j))
// minimizing over unbiased single-world trajectories converges to exact belief-pooled p_*!
__global__ void __launch_bounds__(256, 4) v72_stage2b_revkl_bwd_kernel(
    RlStage2BRevKlConfig cfg,
    RlStage2BRevKlViews v
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= cfg.games) {
        return;
    }
    const int lc = static_cast<int>(v.legal_count[g]);
    if (lc < 2 || (v.hero_mask != nullptr && v.hero_mask[g] == 0U)) {
        return;
    }
    if (v.crit != nullptr && v.stats3 != nullptr) {
        const float cnt = v.stats3[2];
        if (cnt < 0.5F) {
            return;
        }
        const float mean = v.stats3[0] / cnt;
        const float var = fmaxf(0.0F, (v.stats3[1] / cnt) - mean * mean);
        const float std_v = sqrtf(var);
        const bool selected = (std_v > 1.0e-6F)
            ? (v.crit[g] >= mean + cfg.z_cut * std_v)
            : ((g % ((cfg.fallback_stride > 0) ? cfg.fallback_stride : 1)) == 0);
        if (!selected) {
            return;
        }
    }
    const U32 off = v.offsets[g];
    float mx_p = v.logits[off];
    for (int k = 1; k < lc; ++k) {
        mx_p = fmaxf(mx_p, v.logits[off + static_cast<U32>(k)]);
    }
    float sp = 0.0F;
    for (int k = 0; k < lc; ++k) {
        sp += expf(v.logits[off + static_cast<U32>(k)] - mx_p);
    }
    const float inv_sp = 1.0F / fmaxf(sp, 1.0e-30F);
    const float lz_p = mx_p + logf(fmaxf(sp, 1.0e-30F));

    float mean_diff = 0.0F;
    for (int k = 0; k < lc; ++k) {
        const U32 i = off + static_cast<U32>(k);
        const float lp = v.logits[i] - lz_p;
        const float p_cur = expf(v.logits[i] - mx_p) * inv_sp;
        const float lw = v.old_logp[i] + v.q_priv[i] * cfg.inv_tau;
        mean_diff += p_cur * (lp - lw);
    }
    for (int k = 0; k < lc; ++k) {
        const U32 i = off + static_cast<U32>(k);
        const float lp = v.logits[i] - lz_p;
        const float p_cur = expf(v.logits[i] - mx_p) * inv_sp;
        const float lw = v.old_logp[i] + v.q_priv[i] * cfg.inv_tau;
        v.d_logits_io[i] += cfg.weight_scale * p_cur * ((lp - lw) - mean_diff);
    }
    if (v.sd_count_out != nullptr) {
        atomicAdd(v.sd_count_out, 1U);
    }
}

// Doubly-Robust 1-Alternative Sparse Counterfactual Contrast Correction (Frontier Theorem F2).
// Exact unbiased softmax gradient correction (STACK: 0, 1 warp per forked decision):
//   delta_dlogits_k = -grad_scale * pi_k * (1_{k=b} - pi_b) * ((G_b - G_a) - (C_b - C_a)) / (rho * q_b)
__global__ void __launch_bounds__(kThreads, 6) v72_sparse_contrast_bwd_kernel(
    RlSparseContrastConfig cfg,
    RlSparseContrastViews v
) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int fi = static_cast<int>(blockIdx.x) * kWarpsPerBlk + warp;
    if (fi >= cfg.num_forks) {
        return;
    }
    if (v.fork_valid != nullptr && v.fork_valid[fi] == 0U) {
        return;
    }
    int g = cfg.src_offset + fi;
    if (v.fork_src_lane != nullptr && v.fork_src_t != nullptr) {
        const int ft = v.fork_src_t[fi];
        const int sl = v.fork_src_lane[fi];
        if (sl < 0) {
            return;
        }
        if (ft == cfg.cur_t0) {
            g = sl;
        } else if (cfg.cur_t1 >= 0 && ft == cfg.cur_t1) {
            g = cfg.games + sl;
        } else {
            return;
        }
    }
    const U32 off = v.offsets[g];
    const int lc = static_cast<int>(v.legal_count[g]);
    const int alt_k = static_cast<int>(v.fork_alt_idx[fi]);
    const float qb = v.fork_alt_qprob[fi];
    if (lc < 2 || alt_k < 0 || alt_k >= lc || qb <= 1.0e-7F) {
        return;
    }

    float mx = -FLT_MAX;
    for (int a = lane; a < lc; a += kWarp) {
        mx = fmaxf(mx, v.logits[off + static_cast<U32>(a)]);
    }
    mx = warp_max(mx);
    float se = 0.0F;
    for (int a = lane; a < lc; a += kWarp) {
        se += expf(v.logits[off + static_cast<U32>(a)] - mx);
    }
    const float inv_se = 1.0F / fmaxf(warp_sum(se), 1.0e-30F);
    const float pi_b = expf(v.logits[off + static_cast<U32>(alt_k)] - mx) * inv_se;

    float r_b = ((v.fork_g_b[fi] - v.fork_g_a[fi]) - (v.fork_c_b[fi] - v.fork_c_a[fi])) *
        (cfg.inv_fork_prob / qb);
    if (cfg.clip_residual > 0.0F) {
        r_b = fminf(cfg.clip_residual, fmaxf(-cfg.clip_residual, r_b));
    }

    for (int a = lane; a < lc; a += kWarp) {
        const U32 idx = off + static_cast<U32>(a);
        const float pi_k = expf(v.logits[idx] - mx) * inv_se;
        const float ind = (a == alt_k) ? 1.0F : 0.0F;
        v.d_logits_io[idx] += -cfg.grad_scale * pi_k * (ind - pi_b) * r_b;
    }
}

}  // namespace hydra3::v72
