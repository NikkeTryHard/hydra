#include "ddp_runner.hpp"

namespace hydra3::v72::ddp {

void DdpStage2aRunner::run_critic_replay(int gen) {
    if (ranks[0]->replay_ring.filled_waves >= 2 && cfg.critic_replay_passes > 0) {
        const int ft = ranks[0]->replay_ring.filled_ticks();
        const int r_mb = std::max(1, std::min(ft, base_mb_t));
        const bool rr_pack2 = all_pack2 && ((ft & 1) == 0) && ((r_mb & 1) == 0);
        const int n_units = rr_pack2 ? (ft >> 1) : ft;
        const int u_mb = rr_pack2 ? (r_mb >> 1) : r_mb;
        std::vector<std::vector<int>> perms(static_cast<Sz>(W));
        std::vector<U64> rrngs(static_cast<Sz>(W), 0ULL);
        std::vector<int> cursors(static_cast<Sz>(W), 0);
        for (int r = 0; r < W; ++r) {
            perms[static_cast<Sz>(r)].resize(static_cast<Sz>(n_units));
            for (int i = 0; i < n_units; ++i) {
                perms[static_cast<Sz>(r)][static_cast<Sz>(i)] = i;
            }
            rrngs[static_cast<Sz>(r)] = cfg.seed ^
                (static_cast<U64>(gen) * static_cast<U64>(0x517CC1B727220A95ULL)) ^
                (static_cast<U64>(r + 1) * static_cast<U64>(0x9E3779B97F4A7C15ULL));
            detail::V72CriticReplayRing::shuffle_ticks(
                perms[static_cast<Sz>(r)],
                rrngs[static_cast<Sz>(r)]
            );
        }
        const float inv_rmb_w = inv_w / static_cast<float>(r_mb);
        for (int rp = 0; rp < cfg.critic_replay_passes; ++rp) {
            run_ranks(devs, test_same_gpu, [&](int r) {
                auto& rk = *ranks[static_cast<Sz>(r)];
                auto& perm = perms[static_cast<Sz>(r)];
                int& cur = cursors[static_cast<Sz>(r)];
                if (cur + u_mb > n_units) {
                    detail::V72CriticReplayRing::shuffle_ticks(perm, rrngs[static_cast<Sz>(r)]);
                    cur = 0;
                }
                rk.privq.zero_grad(rk.stream);
                for (int k = 0; k < u_mb; ++k) {
                    const int unit = perm[static_cast<Sz>(cur++)];
                    Sz su = static_cast<Sz>(rr_pack2 ? (unit * 2) : unit);
                    int tc0 = rk.replay_ring.tc_slot[su];
                    const int tc1 = rr_pack2 ? rk.replay_ring.tc_slot[su + 1U] : 0;
                    const bool pair2 = rr_pack2 && rk.pack2_enabled && (tc0 > 0) && (tc1 > 0) &&
                        (tc0 + tc1 <= static_cast<int>(2U * cap_cands));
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
                    const std::int8_t* desc_ptr = rk.replay_ring.desc_compact + su * cc * 16U;
                    const U32* off_ptr = rk.replay_ring.offsets + su * b;
                    const std::uint16_t* cf_ptr =
                        (qcfg.is_v73_wire() && rk.replay_ring.cand_feat != nullptr)
                        ? (rk.replay_ring.cand_feat + su * cc * static_cast<Sz>(kV73CandFeatCols))
                        : nullptr;
                    if (pair2 && !pure_vhead_rr_step) {
                        const U32 u_tc0 = static_cast<U32>(tc0);
                        const U32 u_tc1 = static_cast<U32>(rk.replay_ring.tc_slot[su + 1U]);
                        gh200::launch_v72_gh200_pack_pair_offsets(
                            {B, u_tc0},
                            {rk.replay_ring.offsets + su * b,
                             rk.replay_ring.offsets + (su + 1U) * b,
                             rk.pack_offsets},
                            rk.stream
                        );
                        gh200::launch_v72_gh200_pack_pair_cands(
                            {u_tc0, u_tc1},
                            {rk.replay_ring.desc_compact + su * cc * 16U,
                             rk.replay_ring.desc_compact + (su + 1U) * cc * 16U,
                             rk.pack_desc,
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
                             nullptr},
                            rk.stream
                        );
                        if (qcfg.is_v73_wire() && rk.replay_ring.cand_feat != nullptr &&
                            rk.pack_cand_feat != nullptr) {
                            constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
                            ck(cudaMemcpyAsync(
                                   rk.pack_cand_feat,
                                   rk.replay_ring.cand_feat + su * cc * kCfCols,
                                   static_cast<Sz>(u_tc0) * kCfCols * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToDevice,
                                   rk.stream
                               ),
                               "ddp rr pack cf0");
                            ck(cudaMemcpyAsync(
                                   rk.pack_cand_feat + static_cast<Sz>(u_tc0) * kCfCols,
                                   rk.replay_ring.cand_feat + (su + 1U) * cc * kCfCols,
                                   static_cast<Sz>(u_tc1) * kCfCols * sizeof(std::uint16_t),
                                   cudaMemcpyDeviceToDevice,
                                   rk.stream
                               ),
                               "ddp rr pack cf1");
                            cf_ptr = rk.pack_cand_feat;
                        }
                        desc_ptr = rk.pack_desc;
                        off_ptr = rk.pack_offsets;
                    }
                    const int max_ev = pair2
                        ? std::max(rk.replay_ring.ev_slot[su], rk.replay_ring.ev_slot[su + 1U])
                        : rk.replay_ring.ev_slot[su];
                    V72ForwardInput fin_q{};
                    fin_q.batch = b_eff;
                    fin_q.total_cands = pure_vhead_rr_step ? 0 : tc_eff;
                    fin_q.tokens_bf16 = reinterpret_cast<const Bf16*>(
                        rk.replay_ring.tok_priv + su * b * static_cast<Sz>(kV72PrivWireFloats)
                    );
                    if (qcfg.is_v73_wire() && rk.replay_ring.tok_ext != nullptr) {
                        fin_q.tok_ext_bf16 = reinterpret_cast<const Bf16*>(
                            rk.replay_ring.tok_ext +
                            su * b * static_cast<Sz>(kV72SeqLen * kV73TokExtCols)
                        );
                        fin_q.cand_feat_bf16 =
                            pure_vhead_rr_step ? nullptr : reinterpret_cast<const Bf16*>(cf_ptr);
                    }
                    fin_q.desc_i8 = pure_vhead_rr_step ? nullptr : desc_ptr;
                    fin_q.offsets = pure_vhead_rr_step ? nullptr : off_ptr;
                    fin_q.legal_count = pure_vhead_rr_step ? nullptr : (rk.replay_ring.lc + su * b);
                    fin_q.events_u32 = (qcfg.enable_event_gru && max_ev > 0)
                        ? (rk.replay_ring.events_u32 +
                           su * b * static_cast<Sz>(rk.replay_ring.max_events))
                        : nullptr;
                    fin_q.event_lens = (qcfg.enable_event_gru && max_ev > 0)
                        ? (rk.replay_ring.event_lens + su * b)
                        : nullptr;
                    fin_q.event_seq_len = qcfg.enable_event_gru ? max_ev : 0;
                    fin_q.event_stride = qcfg.enable_event_gru ? rk.replay_ring.max_events : 0;
                    fin_q.q_payoff = payoff_vec;
                    if constexpr (requires { fin_q.q_lane_lambda_opt; }) {
                        fin_q.q_lane_lambda_opt = cfg.multi_lambda ? rk.lane_lambda : nullptr;
                        fin_q.q_utility_mode = cfg.utility_mode;
                    }
                    V72ForwardOutput fout_q{};
                    v72_model_forward(rk.privq, rk.ws_q, fin_q, fout_q, true, rk.stream);
                    if (!pure_vhead_rr_step) {
                        if (!gh200_skip_q_tgt_memset) {
                            ck(cudaMemsetAsync(
                                   rk.qt_mb,
                                   0,
                                   static_cast<Sz>(tc_eff) * 4U,
                                   rk.stream
                               ),
                               "ddp rr qt");
                        }
                        ck(cudaMemsetAsync(rk.qm_mb, 0, static_cast<Sz>(tc_eff) * 4U, rk.stream),
                           "ddp rr qm");
                        if (cfg.dist_q_rank4) {
                            if (!gh200_skip_q_tgt_memset) {
                                ck(cudaMemsetAsync(
                                       rk.qrk4_t_mb,
                                       0,
                                       static_cast<Sz>(tc_eff) * 16U,
                                       rk.stream
                                   ),
                                   "ddp rr qrt");
                            }
                            ck(cudaMemsetAsync(
                                   rk.qrk4_m_mb,
                                   0,
                                   static_cast<Sz>(tc_eff) * 4U,
                                   rk.stream
                               ),
                               "ddp rr qrm");
                            if (qboost4_active) {
                                if (!gh200_skip_q_tgt_memset) {
                                    ck(cudaMemsetAsync(
                                           rk.qrk4_opp_t_mb,
                                           0,
                                           static_cast<Sz>(tc_eff) * 48U,
                                           rk.stream
                                       ),
                                       "ddp rr qrot");
                                }
                                ck(cudaMemsetAsync(
                                       rk.qrk4_opp_m_mb,
                                       0,
                                       static_cast<Sz>(tc_eff) * 4U,
                                       rk.stream
                                   ),
                                   "ddp rr qrom");
                            }
                        }
                        launch_v72_scatter_chosen_q_targets(
                            b_eff,
                            {fin_q.offsets,
                             fin_q.legal_count,
                             rk.replay_ring.chosen_idx + su * b,
                             rk.replay_ring.ret + su * b,
                             rk.qt_mb,
                             rk.qm_mb,
                             cfg.dist_q_rank4 ? (rk.replay_ring.rank4_soft_tgt + su * b * 16U)
                                              : nullptr,
                             cfg.dist_q_rank4 ? rk.qrk4_t_mb : nullptr,
                             cfg.dist_q_rank4 ? rk.qrk4_m_mb : nullptr,
                             qboost4_active ? rk.qrk4_opp_t_mb : nullptr,
                             qboost4_active ? rk.qrk4_opp_m_mb : nullptr,
                             B,
                             rk.tv_ring.enabled()},
                            rk.stream
                        );
                    }
                    V72LossTargets qt{};
                    qt.q_targets = pure_vhead_rr_step ? nullptr : rk.qt_mb;
                    qt.q_mask = pure_vhead_rr_step ? nullptr : rk.qm_mb;
                    qt.q_weight =
                        (cfg.dist_q_rank4 ? (cfg.q_mse_weight * inv_rmb_w) : inv_rmb_w) * w_mult;
                    qt.q_huber_delta = cfg.q_huber_delta;
                    qt.q_rank4_soft_targets =
                        (cfg.dist_q_rank4 && !pure_vhead_rr_step) ? rk.qrk4_t_mb : nullptr;
                    qt.q_rank4_mask =
                        (cfg.dist_q_rank4 && !pure_vhead_rr_step) ? rk.qrk4_m_mb : nullptr;
                    qt.q_rank4_weight =
                        cfg.dist_q_rank4 ? (cfg.q_rk4_weight * inv_rmb_w * w_mult) : 0.0F;
                    qt.q_rank4_opp_soft_targets = qboost4_active ? rk.qrk4_opp_t_mb : nullptr;
                    qt.q_rank4_opp_mask = qboost4_active ? rk.qrk4_opp_m_mb : nullptr;
                    qt.fix_qmse_jacobian = cfg.fix_qmse_jacobian;
                    qt.rank4_soft_targets = rk.replay_ring.rank4_soft_tgt + su * b * 16U;
                    qt.rank4_weight = std::max(cfg.rank4_weight, 1.0F) * inv_rmb_w * w_mult;
                    qt.hlgauss_targets = rk.replay_ring.hlgauss_tgt + su * b;
                    qt.hlgauss_mask = rk.replay_ring.hlgauss_mask + su * b;
                    qt.hlgauss_weight = cfg.hlgauss_weight * inv_rmb_w * w_mult;
                    if constexpr (requires { qt.q_lane_lambda_opt; }) {
                        qt.q_lane_lambda_opt = cfg.multi_lambda ? rk.lane_lambda : nullptr;
                        qt.q_utility_mode = cfg.utility_mode;
                    }
                    v72_model_backward_and_loss(
                        rk.privq,
                        rk.ws_q,
                        fin_q,
                        qt,
                        rk.replay_cl7,
                        rk.stream
                    );
                }
            });
            ddp.allreduce_sum_f32(q_gbufs, q_numel, streams);
            ++q_step;
            run_ranks(devs, test_same_gpu, [&](int r) {
                auto& rk = *ranks[static_cast<Sz>(r)];
                if (cfg.use_muon) {
                    V72OptConfig ocfg{};
                    ocfg.lr_muon = cur_critic_lr * cfg.muon_lr_ratio;
                    ocfg.lr_adamw = cur_critic_lr;
                    ocfg.muon_wd = (cfg.critic_muon_wd >= 0.0F) ? cfg.critic_muon_wd : cfg.muon_wd;
                    ocfg.adam_wd = cfg.critic_wd;
                    ocfg.max_grad_norm = cfg.max_grad_norm;
                    ocfg.v73_new_layer_lr_mult = cur_v73_lr_mult;
                    ocfg.l2_init_wd = cfg.critic_l2_init_wd;
                    ocfg.step_idx = q_step;
                    apply_muon_recipe_cfg_ddp(cfg, ocfg);
                    v72_model_optimizer_step(rk.privq, rk.opt_q_muon, rk.ws_q, ocfg, rk.stream);
                } else {
                    const bool use_q_l2i =
                        (cfg.critic_l2_init_wd > 0.0F && rk.privq.init_f32 != nullptr);
                    step_adam(
                        rk.privq,
                        rk.qm,
                        rk.qv,
                        rk.qgn,
                        rk.qnf,
                        rk.q_wd_mask,
                        use_q_l2i ? rk.privq.init_f32 : nullptr,
                        cur_critic_lr,
                        use_q_l2i ? cfg.critic_l2_init_wd : cfg.critic_wd,
                        cfg.max_grad_norm,
                        q_step,
                        rk.stream
                    );
                }
                if (qcfg.enable_s3_equiv) {
                    v72_project_s3_equiv(rk.privq, rk.stream);
                }
            });
        }
    }

    replay_ran_this_gen = (ranks[0]->replay_ring.filled_waves >= 2 && cfg.critic_replay_passes > 0);
}

}  // namespace hydra3::v72::ddp
