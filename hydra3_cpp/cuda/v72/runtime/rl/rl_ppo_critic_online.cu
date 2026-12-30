#include "rl_ppo_state.cuh"

namespace hydra3::v72::rl {

void RlPpoRun::critic_online_mb(
    int ep,
    int t0,
    int t1,
    const std::vector<int>& critic_perm,
    float inv_mb
) {
    for (int idx = t0; idx < t1;) {
        const int t = critic_perm[static_cast<Sz>(idx)];
        const Sz tu = static_cast<Sz>(t);
        const Sz bu = static_cast<Sz>(B);
        const Sz ccu = static_cast<Sz>(rb.cap_cands);
        const int tc = tc_per_t[tu];
        if (tc <= 0) {
            ++idx;
            continue;
        }
        const bool pair2 = pack2_enabled && (idx + 1 < t1) &&
            (critic_perm[static_cast<Sz>(idx + 1)] == t + 1) && (tc_per_t[tu + 1U] > 0) &&
            (tc + tc_per_t[tu + 1U] <= 2 * cap_cands);
        const bool use_fork_pair = (ep == 0) && fork_ran_this_gen &&
            (step_has_fork[tu] || (pair2 && step_has_fork[tu + 1U]));
        if (skip_ro_critic && !use_fork_pair) {
            idx += pair2 ? 2 : 1;
            continue;
        }
        const bool pure_vhead_ro_step =
            (cfg.q_mse_weight <= 0.0F && cfg.q_rk4_weight <= 0.0F && !use_fork_pair &&
             !regret_active && !qboost4_active);
        const int b_eff = pair2 ? (2 * B) : B;
        const int tc_eff = pair2 ? (tc + tc_per_t[tu + 1U]) : tc;
        const float w_mult = pair2 ? 2.0F : 1.0F;
        const std::int8_t* desc_ptr = rb.desc_compact + tu * ccu * 16U;
        const U32* off_ptr = rb.offsets + tu * bu;
        const float* beh_src_q = has_league ? rb.beh_logp : rb.old_logp;
        const float* beh_ptr = regret_active ? (beh_src_q + tu * ccu) : nullptr;
        const std::uint16_t* cf_ptr = qcfg.is_v73_wire()
            ? (rb.cand_feat_c + tu * ccu * static_cast<Sz>(kV73CandFeatCols))
            : nullptr;
        if (pair2 && !pure_vhead_ro_step) {
            const U32 u_tc0 = static_cast<U32>(tc);
            const U32 u_tc1 = static_cast<U32>(tc_per_t[tu + 1U]);
            pack_pair_offsets(
                B,
                u_tc0,
                rb.offsets + tu * bu,
                rb.offsets + (tu + 1U) * bu,
                rb.pack_offsets
            );
            pack_pair_cands(
                u_tc0,
                u_tc1,
                rb.desc_compact + tu * ccu * 16U,
                rb.desc_compact + (tu + 1U) * ccu * 16U,
                rb.pack_desc,
                regret_active ? (beh_src_q + tu * ccu) : nullptr,
                regret_active ? (beh_src_q + (tu + 1U) * ccu) : nullptr,
                regret_active ? rb.pack_old_logp : nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr,
                nullptr
            );
            if (qcfg.is_v73_wire() && rb.pack_cand_feat != nullptr) {
                constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
                ck(cudaMemcpyAsync(
                       rb.pack_cand_feat,
                       rb.cand_feat_c + tu * ccu * kCfCols,
                       static_cast<Sz>(u_tc0) * kCfCols * sizeof(std::uint16_t),
                       cudaMemcpyDeviceToDevice,
                       stream
                   ),
                   "rl pack ccf0");
                ck(cudaMemcpyAsync(
                       rb.pack_cand_feat + static_cast<Sz>(u_tc0) * kCfCols,
                       rb.cand_feat_c + (tu + 1U) * ccu * kCfCols,
                       static_cast<Sz>(u_tc1) * kCfCols * sizeof(std::uint16_t),
                       cudaMemcpyDeviceToDevice,
                       stream
                   ),
                   "rl pack ccf1");
                cf_ptr = rb.pack_cand_feat;
            }
            desc_ptr = rb.pack_desc;
            off_ptr = rb.pack_offsets;
            beh_ptr = regret_active ? rb.pack_old_logp : nullptr;
        }

        V72ForwardInput fin_q{};
        fin_q.batch = b_eff;
        fin_q.total_cands = pure_vhead_ro_step ? 0 : tc_eff;
        fin_q.tokens_bf16 = reinterpret_cast<const Bf16*>(
            rb.tok_priv + tu * bu * static_cast<Sz>(kV72PrivWireFloats)
        );
        if (qcfg.is_v73_wire()) {
            fin_q.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                rb.tok_ext + tu * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
            );
            fin_q.cand_feat_bf16 =
                pure_vhead_ro_step ? nullptr : reinterpret_cast<const Bf16*>(cf_ptr);
        }
        fin_q.desc_i8 = pure_vhead_ro_step ? nullptr : desc_ptr;
        fin_q.offsets = pure_vhead_ro_step ? nullptr : off_ptr;
        fin_q.legal_count = pure_vhead_ro_step ? nullptr : (rb.lc + tu * bu);
        const int max_ev = pair2 ? std::max(ev_per_t[tu], ev_per_t[tu + 1U]) : ev_per_t[tu];
        fin_q.events_u32 =
            (qcfg.enable_event_gru && max_ev > 0) ? (rb.events_u32 + tu * bu * ev_s) : nullptr;
        fin_q.event_lens =
            (qcfg.enable_event_gru && max_ev > 0) ? (rb.event_lens + tu * bu) : nullptr;
        fin_q.event_seq_len = qcfg.enable_event_gru ? max_ev : 0;
        fin_q.event_stride = qcfg.enable_event_gru ? ev_stride : 0;
        fin_q.emit_regret_head = regret_active;
        fin_q.q_payoff = payoff_vec;
        if constexpr (requires { fin_q.q_lane_lambda_opt; }) {
            fin_q.q_lane_lambda_opt = cfg.multi_lambda ? rb.lane_lambda : nullptr;
            fin_q.q_utility_mode = cfg.utility_mode;
        }

        V72ForwardOutput fout_q{};
        v72_model_forward(privq, ws_privq, fin_q, fout_q, true, stream);

        if (!pure_vhead_ro_step) {
            if (!gh200_skip_q_tgt_memset) {
                ck(cudaMemsetAsync(rb.q_tgt_mb, 0, static_cast<Sz>(tc_eff) * sizeof(float), stream),
                   "zero q_tgt");
            }
            ck(cudaMemsetAsync(rb.q_mask_mb, 0, static_cast<Sz>(tc_eff) * sizeof(float), stream),
               "zero q_mask");
            if (cfg.dist_q_rank4) {
                if (!gh200_skip_q_tgt_memset) {
                    ck(cudaMemsetAsync(
                           rb.q_rk4_tgt_mb,
                           0,
                           static_cast<Sz>(tc_eff) * 4U * sizeof(float),
                           stream
                       ),
                       "zero q_rk4_tgt");
                }
                ck(cudaMemsetAsync(
                       rb.q_rk4_mask_mb,
                       0,
                       static_cast<Sz>(tc_eff) * sizeof(float),
                       stream
                   ),
                   "zero q_rk4_mask");
                if (qboost4_active) {
                    if (!gh200_skip_q_tgt_memset) {
                        ck(cudaMemsetAsync(
                               rb.q_rk4_opp_tgt_mb,
                               0,
                               static_cast<Sz>(tc_eff) * 12U * sizeof(float),
                               stream
                           ),
                           "zero q_rk4_opp_tgt");
                    }
                    ck(cudaMemsetAsync(
                           rb.q_rk4_opp_mask_mb,
                           0,
                           static_cast<Sz>(tc_eff) * sizeof(float),
                           stream
                       ),
                       "zero q_rk4_opp_mask");
                }
            }
            launch_v72_scatter_chosen_q_targets(
                b_eff,
                {fin_q.offsets,
                 fin_q.legal_count,
                 rb.chosen_idx + tu * bu,
                 rb.ret + tu * bu,
                 rb.q_tgt_mb,
                 rb.q_mask_mb,
                 cfg.dist_q_rank4 ? (rb.rank4_soft_tgt + tu * bu * 16U) : nullptr,
                 cfg.dist_q_rank4 ? rb.q_rk4_tgt_mb : nullptr,
                 cfg.dist_q_rank4 ? rb.q_rk4_mask_mb : nullptr,
                 qboost4_active ? rb.q_rk4_opp_tgt_mb : nullptr,
                 qboost4_active ? rb.q_rk4_opp_mask_mb : nullptr,
                 B,
                 tv_ring.enabled(),
                 has_league ? (rb.hero_mask + tu * bu) : nullptr},
                stream
            );
        }

        if (use_fork_pair) {
            ck(cudaMemsetAsync(
                   rb.q_pair_grad_mb,
                   0,
                   static_cast<Sz>(tc_eff) * sizeof(float),
                   stream
               ),
               "zero q_pair_grad");
            launch_v72_fork_scatter_critic_pair(
                {fin_q.offsets,
                 fin_q.legal_count,
                 rb.chosen_idx + tu * bu,
                 rb.fork_valid,
                 rb.fork_alt_idx,
                 rb.fork_g_a,
                 rb.fork_g_b,
                 rb.fork_rk4_b,
                 fout_q.action_logits,
                 rb.q_tgt_mb,
                 rb.q_mask_mb,
                 cfg.dist_q_rank4 ? rb.q_rk4_tgt_mb : nullptr,
                 cfg.dist_q_rank4 ? rb.q_rk4_mask_mb : nullptr,
                 rb.q_pair_grad_mb,
                 rb.fork_src_lane,
                 rb.fork_src_t,
                 0,
                 num_forks,
                 t,
                 pair2 ? (t + 1) : -1,
                 B,
                 cfg.fork_pair_weight,
                 num_mb_critic,
                 tv_ring.enabled()},
                stream
            );
        }

        if (regret_active && fout_q.regret_logits != nullptr) {
            launch_v72_regret_gauge_grad(
                {fin_q.offsets,
                 fin_q.legal_count,
                 beh_ptr,
                 fout_q.regret_logits,
                 rb.regret_grad_mb,
                 b_eff,
                 cfg.regret_gauge_weight * inv_mb * w_mult,
                 B,
                 tv_ring.enabled(),
                 has_league ? (rb.hero_mask + tu * bu) : nullptr},
                stream
            );
            if (use_fork_pair) {
                launch_v72_fork_scatter_regret_pair(
                    {fin_q.offsets,
                     fin_q.legal_count,
                     rb.chosen_idx + tu * bu,
                     rb.fork_valid,
                     rb.fork_alt_idx,
                     rb.fork_g_a,
                     rb.fork_g_b,
                     fout_q.regret_logits,
                     rb.regret_grad_mb,
                     rb.regret_metrics2,
                     rb.fork_src_lane,
                     rb.fork_src_t,
                     num_forks,
                     t,
                     pair2 ? (t + 1) : -1,
                     B,
                     cfg.regret_weight,
                     cfg.regret_huber_delta,
                     num_mb_critic,
                     tv_ring.enabled()},
                    stream
                );
            }
        }

        V72LossTargets qtgt{};
        qtgt.q_targets = pure_vhead_ro_step ? nullptr : rb.q_tgt_mb;
        qtgt.q_mask = pure_vhead_ro_step ? nullptr : rb.q_mask_mb;
        qtgt.q_weight = (cfg.q_mse_weight <= 0.0F)
            ? 0.0F
            : ((cfg.dist_q_rank4 ? (cfg.q_mse_weight * inv_mb) : inv_mb) * w_mult * eff_ro_w);
        qtgt.q_huber_delta = cfg.q_huber_delta;
        qtgt.q_rank4_soft_targets =
            (cfg.dist_q_rank4 && !pure_vhead_ro_step) ? rb.q_rk4_tgt_mb : nullptr;
        qtgt.q_rank4_mask = (cfg.dist_q_rank4 && !pure_vhead_ro_step) ? rb.q_rk4_mask_mb : nullptr;
        qtgt.q_rank4_weight =
            cfg.dist_q_rank4 ? (cfg.q_rk4_weight * inv_mb * w_mult * eff_ro_w) : 0.0F;
        qtgt.q_rank4_opp_soft_targets = qboost4_active ? rb.q_rk4_opp_tgt_mb : nullptr;
        qtgt.q_rank4_opp_mask = qboost4_active ? rb.q_rk4_opp_mask_mb : nullptr;
        qtgt.fix_qmse_jacobian = cfg.fix_qmse_jacobian;
        qtgt.q_pair_grad_in = use_fork_pair ? rb.q_pair_grad_mb : nullptr;
        qtgt.regret_grad_in =
            (regret_active && fout_q.regret_logits != nullptr) ? rb.regret_grad_mb : nullptr;
        const float q_rk4_w = std::max(cfg.rank4_weight, 1.0F);
        qtgt.rank4_soft_targets = rb.rank4_soft_tgt + tu * bu * 16U;
        qtgt.rank4_weight = q_rk4_w * inv_mb * w_mult * eff_ro_w;
        qtgt.hlgauss_targets = rb.hlgauss_tgt + tu * bu;
        qtgt.hlgauss_mask = rb.hlgauss_mask + tu * bu;
        qtgt.hlgauss_weight = cfg.hlgauss_weight * inv_mb * w_mult * eff_ro_w;
        if constexpr (requires { qtgt.q_lane_lambda_opt; }) {
            qtgt.q_lane_lambda_opt = cfg.multi_lambda ? rb.lane_lambda : nullptr;
            qtgt.q_utility_mode = cfg.utility_mode;
        }
        v72_model_backward_and_loss(privq, ws_privq, fin_q, qtgt, rb.critic_loss7, stream);
        idx += pair2 ? 2 : 1;
    }
}

}  // namespace hydra3::v72::rl
