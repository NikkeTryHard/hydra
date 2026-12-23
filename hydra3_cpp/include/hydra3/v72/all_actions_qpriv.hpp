#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace hydra3::v72 {

// Lean-4-Proven Unbiased All-Actions Privileged-Q Policy Gradient (§0 Theorem G6 & §2.3):
//   E_{w ~ P(.|I_t)}[ sum_a grad pi_theta(a|I_t) * (Q_priv(w,a) - V_exp(w)) ]
//     == sum_a grad pi_theta(a|I_t) * Q_bar(I_t, a)
// Zero strategy fusion, exact zero-mean baseline V_exp = sum_a pi_old(a) Q_priv(w, a),
// importance-ratio clipped per legal action, cleanly blended with DAPO chosen-action loss.

struct AllActionsQPrivConfig {
    int batch = 0;  // number of decisions
    float alpha_q = 0.5F;  // blend weight on all-actions Q_priv surrogate [0..1]
    float adv_clip = 5.0F;  // clip A_q(w, a) to [-adv_clip, +adv_clip]
    float clip_lo = 0.20F;  // PPO/DAPO lower ratio clip (1 - clip_lo)
    float clip_hi = 0.28F;  // DAPO clip-higher upper ratio clip (1 + clip_hi)
    float dual_clip = 2.0F;  // dual-clip floor for negative chosen advantages
    float loss_scale = 1.0F;  // 1 / total_decisions
    bool dr_control_variate =
        false;  // Frontier §4.2: g = c*sum d(pi)*A_q + d(log pi_A)*(adv_td - c*A_q[A]) (zero bias!)
    // ADR-V72-038 Tier-1 VR extensions (all default false => 100% bit-exact legacy behavior):
    bool live_vpi = false;  // VR-1C: stop-grad live V^{pi_theta} = sg(sum_a pi_theta(a) Q(a))
    bool kuba_baseline = false;  // VR-1D: Kuba et al. optimal discrete baseline in actor DR
    bool adaptive_cstar = false;  // VR-1D: lagged-EMA category-stratified c*_kappa in [0, 1]
    float cstar_cat[4] = {1.0F, 1.0F, 1.0F, 1.0F};
    bool is_on_policy_ep0 = true;  // R-02: gate kuba_baseline strictly to on-policy ep==0 (!DR)
    float adv_scale = 1.0F;  // optional fixed physical scaling (1 / adv_fixed_scale) on adv & A_q
    float dr_p_gate_p0 = 0.0F;  // >0 => symmetric per-action DR weight min(1, p_old / p0)
    // D2: Coupled Asymmetric Huber-Bounded SPO (h_BSPO_v2, mb >= 2; false => bit-exact PPO/DAPO)
    bool use_hbspo = false;
    float hbspo_eps_mult = 1.4F;
    float hbspo_r_max = 2.0F;
};

struct AllActionsQPrivViews {
    const std::uint32_t* offsets = nullptr;  // [B] ragged row offset per decision
    const std::uint8_t* legal_count = nullptr;  // [B] legal action count per decision
    const std::uint8_t* chosen_idx = nullptr;  // [B] chosen action index in [0..lc-1]
    const float* logits = nullptr;  // [R] current actor policy logits
    const float* old_logp = nullptr;  // [R] behavior policy log pi_old(a) for ALL legal actions
    const float* q_priv = nullptr;  // [R] stop-grad Q_priv_ema(w, a) for ALL legal actions
    const float* adv_td_chosen = nullptr;  // [B] G_gae - V_priv_ema(w) for chosen action
    float* d_logits = nullptr;  // [R] output gradient dL/dlogits (accumulated or overwritten)
    float* loss_out = nullptr;  // [2] atomicAdd {all_act_loss_sum, dapo_loss_sum}
    float* diag_out =
        nullptr;  // optional [6] atomicAdd {clip, dual_clip, n_valid, adv, adv2, rdev}
    const std::uint8_t* hero_mask = nullptr;  // optional [B] skip non-hero seats in league mode
    const std::uint8_t* cat_win = nullptr;  // optional [B] bits[0..1]=cat(0..3) for adaptive c*
    float* cstar_stats_out = nullptr;  // optional [8] atomicAdd {cov_num[0..3], var_den[0..3]}
};

void launch_v72_all_actions_qpriv_loss(
    const AllActionsQPrivConfig& cfg,
    const AllActionsQPrivViews& v,
    cudaStream_t stream
);

}  // namespace hydra3::v72
