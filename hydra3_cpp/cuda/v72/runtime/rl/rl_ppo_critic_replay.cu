#include "rl_ppo_state.cuh"

namespace hydra3::v72::rl {

void RlPpoRun::critic_replay_passes() {
    // Optional Asymmetric PrivQCritic Shuffled Replay Passes (Miai C / arXiv:2605.19235)
    if (replay_ring.filled_waves >= 2 && cfg.critic_replay_passes > 0) {
        const int ft = replay_ring.filled_ticks();
        const int r_mb = std::max(1, std::min(ft, std::max(1, std::min(T, cfg.minibatch_steps))));
        const bool rr_pack2 = use_gh200 && pack2_enabled && ((ft & 1) == 0) && ((r_mb & 1) == 0);
        const int n_units = rr_pack2 ? (ft >> 1) : ft;
        const int u_mb = rr_pack2 ? (r_mb >> 1) : r_mb;
        std::vector<int> perm(static_cast<Sz>(n_units));
        std::iota(perm.begin(), perm.end(), 0);
        U64 rrng = cfg.seed ^ (static_cast<U64>(gen) * static_cast<U64>(0x517CC1B727220A95ULL));
        detail::V72CriticReplayRing::shuffle_ticks(perm, rrng);
        int cursor = 0;
        const Sz bu = static_cast<Sz>(B);
        const Sz ccu = static_cast<Sz>(rb.cap_cands);
        const float q_rk4_w = std::max(cfg.rank4_weight, 1.0F);
        for (int rp = 0; rp < cfg.critic_replay_passes; ++rp) {
            if (cursor + u_mb > n_units) {
                detail::V72CriticReplayRing::shuffle_ticks(perm, rrng);
                cursor = 0;
            }
            const float inv_rmb = 1.0F / static_cast<float>(r_mb);
            privq.zero_grad(stream);
            for (int k = 0; k < u_mb; ++k) {
                const int unit = perm[static_cast<Sz>(cursor++)];
                Sz su = static_cast<Sz>(rr_pack2 ? (unit * 2) : unit);
                int tc0 = replay_ring.tc_slot[su];
                const int tc1 = rr_pack2 ? replay_ring.tc_slot[su + 1U] : 0;
                const bool pair2 =
                    rr_pack2 && (tc0 > 0) && (tc1 > 0) && (tc0 + tc1 <= 2 * cap_cands);
                if (!pair2 && tc0 <= 0) {
                    if (rr_pack2 && tc1 > 0) {
                        su += 1U;
                        tc0 = tc1;
                    } else {
                        continue;
                    }
                }
                const bool pure_vhead_rr_step =
                    (cfg.dist_q_rank4 && cfg.q_mse_weight <= 0.0F && cfg.q_rk4_weight <= 0.0F &&
                     !qboost4_active);
                const int b_eff = pair2 ? (2 * B) : B;
                const int tc_eff = pair2 ? (tc0 + tc1) : tc0;
                const float w_mult = pair2 ? 2.0F : 1.0F;
                const std::int8_t* desc_ptr = replay_ring.desc_compact + su * ccu * 16U;
                const U32* off_ptr = replay_ring.offsets + su * bu;
                const std::uint16_t* cf_ptr =
                    (qcfg.is_v73_wire() && replay_ring.cand_feat != nullptr)
                    ? (replay_ring.cand_feat + su * ccu * static_cast<Sz>(kV73CandFeatCols))
                    : nullptr;
                if (pair2 && !pure_vhead_rr_step) {
                    const U32 u_tc0 = static_cast<U32>(tc0);
                    const U32 u_tc1 = static_cast<U32>(replay_ring.tc_slot[su + 1U]);
                    pack_pair_offsets(
                        B,
                        u_tc0,
                        replay_ring.offsets + su * bu,
                        replay_ring.offsets + (su + 1U) * bu,
                        rb.pack_offsets
                    );
                    pack_pair_cands(
                        u_tc0,
                        u_tc1,
                        replay_ring.desc_compact + su * ccu * 16U,
                        replay_ring.desc_compact + (su + 1U) * ccu * 16U,
                        rb.pack_desc,
                        nullptr,
                        nullptr,
                        nullptr,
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
                    if (qcfg.is_v73_wire() && replay_ring.cand_feat != nullptr &&
                        rb.pack_cand_feat != nullptr) {
                        constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
                        ck(cudaMemcpyAsync(
                               rb.pack_cand_feat,
                               replay_ring.cand_feat + su * ccu * kCfCols,
                               static_cast<Sz>(u_tc0) * kCfCols * sizeof(std::uint16_t),
                               cudaMemcpyDeviceToDevice,
                               stream
                           ),
                           "rl rr pack cf0");
                        ck(cudaMemcpyAsync(
                               rb.pack_cand_feat + static_cast<Sz>(u_tc0) * kCfCols,
                               replay_ring.cand_feat + (su + 1U) * ccu * kCfCols,
                               static_cast<Sz>(u_tc1) * kCfCols * sizeof(std::uint16_t),
                               cudaMemcpyDeviceToDevice,
                               stream
                           ),
                           "rl rr pack cf1");
                        cf_ptr = rb.pack_cand_feat;
                    }
                    desc_ptr = rb.pack_desc;
                    off_ptr = rb.pack_offsets;
                }
                const int max_ev = pair2
                    ? std::max(replay_ring.ev_slot[su], replay_ring.ev_slot[su + 1U])
                    : replay_ring.ev_slot[su];
                V72ForwardInput fin_q{};
                fin_q.batch = b_eff;
                fin_q.total_cands = pure_vhead_rr_step ? 0 : tc_eff;
                fin_q.tokens_bf16 = reinterpret_cast<const Bf16*>(
                    replay_ring.tok_priv + su * bu * static_cast<Sz>(kV72PrivWireFloats)
                );
                if (qcfg.is_v73_wire() && replay_ring.tok_ext != nullptr) {
                    fin_q.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                        replay_ring.tok_ext + su * bu * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                    );
                    fin_q.cand_feat_bf16 =
                        pure_vhead_rr_step ? nullptr : reinterpret_cast<const Bf16*>(cf_ptr);
                }
                fin_q.desc_i8 = pure_vhead_rr_step ? nullptr : desc_ptr;
                fin_q.offsets = pure_vhead_rr_step ? nullptr : off_ptr;
                fin_q.legal_count = pure_vhead_rr_step ? nullptr : (replay_ring.lc + su * bu);
                fin_q.events_u32 = (qcfg.enable_event_gru && max_ev > 0)
                    ? (replay_ring.events_u32 + su * bu * static_cast<Sz>(replay_ring.max_events))
                    : nullptr;
                fin_q.event_lens = (qcfg.enable_event_gru && max_ev > 0)
                    ? (replay_ring.event_lens + su * bu)
                    : nullptr;
                fin_q.event_seq_len = qcfg.enable_event_gru ? max_ev : 0;
                fin_q.event_stride = qcfg.enable_event_gru ? replay_ring.max_events : 0;
                fin_q.q_payoff = payoff_vec;
                if constexpr (requires { fin_q.q_lane_lambda_opt; }) {
                    fin_q.q_lane_lambda_opt = cfg.multi_lambda ? rb.lane_lambda : nullptr;
                    fin_q.q_utility_mode = cfg.utility_mode;
                }
                V72ForwardOutput fout_q{};
                v72_model_forward(privq, ws_privq, fin_q, fout_q, true, stream);
                if (!pure_vhead_rr_step) {
                    if (!gh200_skip_q_tgt_memset) {
                        ck(cudaMemsetAsync(rb.q_tgt_mb, 0, static_cast<Sz>(tc_eff) * 4U, stream),
                           "rr zqt");
                    }
                    ck(cudaMemsetAsync(rb.q_mask_mb, 0, static_cast<Sz>(tc_eff) * 4U, stream),
                       "rr zqm");
                    if (cfg.dist_q_rank4) {
                        if (!gh200_skip_q_tgt_memset) {
                            ck(cudaMemsetAsync(
                                   rb.q_rk4_tgt_mb,
                                   0,
                                   static_cast<Sz>(tc_eff) * 16U,
                                   stream
                               ),
                               "rr zqr");
                        }
                        ck(cudaMemsetAsync(
                               rb.q_rk4_mask_mb,
                               0,
                               static_cast<Sz>(tc_eff) * 4U,
                               stream
                           ),
                           "rr zqrm");
                        if (qboost4_active) {
                            if (!gh200_skip_q_tgt_memset) {
                                ck(cudaMemsetAsync(
                                       rb.q_rk4_opp_tgt_mb,
                                       0,
                                       static_cast<Sz>(tc_eff) * 48U,
                                       stream
                                   ),
                                   "rr zqro");
                            }
                            ck(cudaMemsetAsync(
                                   rb.q_rk4_opp_mask_mb,
                                   0,
                                   static_cast<Sz>(tc_eff) * 4U,
                                   stream
                               ),
                               "rr zqrom");
                        }
                    }
                    launch_v72_scatter_chosen_q_targets(
                        b_eff,
                        {fin_q.offsets,
                         fin_q.legal_count,
                         replay_ring.chosen_idx + su * bu,
                         replay_ring.ret + su * bu,
                         rb.q_tgt_mb,
                         rb.q_mask_mb,
                         cfg.dist_q_rank4 ? (replay_ring.rank4_soft_tgt + su * bu * 16U) : nullptr,
                         cfg.dist_q_rank4 ? rb.q_rk4_tgt_mb : nullptr,
                         cfg.dist_q_rank4 ? rb.q_rk4_mask_mb : nullptr,
                         qboost4_active ? rb.q_rk4_opp_tgt_mb : nullptr,
                         qboost4_active ? rb.q_rk4_opp_mask_mb : nullptr,
                         B,
                         tv_ring.enabled()},
                        stream
                    );
                }
                V72LossTargets qtgt{};
                qtgt.q_targets = pure_vhead_rr_step ? nullptr : rb.q_tgt_mb;
                qtgt.q_mask = pure_vhead_rr_step ? nullptr : rb.q_mask_mb;
                qtgt.q_weight =
                    (cfg.dist_q_rank4 ? (cfg.q_mse_weight * inv_rmb) : inv_rmb) * w_mult;
                qtgt.q_huber_delta = cfg.q_huber_delta;
                qtgt.q_rank4_soft_targets =
                    (cfg.dist_q_rank4 && !pure_vhead_rr_step) ? rb.q_rk4_tgt_mb : nullptr;
                qtgt.q_rank4_mask =
                    (cfg.dist_q_rank4 && !pure_vhead_rr_step) ? rb.q_rk4_mask_mb : nullptr;
                qtgt.q_rank4_weight =
                    cfg.dist_q_rank4 ? (cfg.q_rk4_weight * inv_rmb * w_mult) : 0.0F;
                qtgt.q_rank4_opp_soft_targets = qboost4_active ? rb.q_rk4_opp_tgt_mb : nullptr;
                qtgt.q_rank4_opp_mask = qboost4_active ? rb.q_rk4_opp_mask_mb : nullptr;
                qtgt.fix_qmse_jacobian = cfg.fix_qmse_jacobian;
                qtgt.rank4_soft_targets = replay_ring.rank4_soft_tgt + su * bu * 16U;
                qtgt.rank4_weight = q_rk4_w * inv_rmb * w_mult;
                qtgt.hlgauss_targets = replay_ring.hlgauss_tgt + su * bu;
                qtgt.hlgauss_mask = replay_ring.hlgauss_mask + su * bu;
                qtgt.hlgauss_weight = cfg.hlgauss_weight * inv_rmb * w_mult;
                if constexpr (requires { qtgt.q_lane_lambda_opt; }) {
                    qtgt.q_lane_lambda_opt = cfg.multi_lambda ? rb.lane_lambda : nullptr;
                    qtgt.q_utility_mode = cfg.utility_mode;
                }
                v72_model_backward_and_loss(privq, ws_privq, fin_q, qtgt, rb.replay_loss7, stream);
            }
            step_critic_optimizer();
        }
    }
}

}  // namespace hydra3::v72::rl
